#!/usr/bin/env python3
"""Zero-fit measurement audit: all users/days and raw neighborhoods of violations.
Never changes state preprocessing, timestamps, labels, physical gates or protocols.
"""
import argparse
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from nilm.v3_runtime.pipeline.power_foundation import sha,dump,verify_files


def daily_table(frame,user,coverage):
    """Report incomplete days too; a complete day requires 96 finite grid samples."""
    frame=frame.copy().sort_index()
    if frame.index.has_duplicates or frame.index.hasnans:
        raise ValueError('duplicate/invalid measurement timestamps')
    records=[]
    for day in pd.date_range(frame.index.min().normalize(),frame.index.max().normalize(),freq='D'):
        part=frame.loc[frame.index.normalize()==day]
        expected=pd.date_range(day,periods=96,freq='15min')
        finite=np.isfinite(part[['bus','truth']].to_numpy(float)).all(axis=1)
        complete=len(part)==96 and part.index.equals(expected) and bool(finite.all())
        valid=part.loc[finite]
        bus=float(valid.bus.sum())
        target=float(valid.truth.sum())
        records.append(dict(user_key=user,date=day.date().isoformat(),coverage=coverage,
            rows=len(part),finite_rows=int(finite.sum()),complete=complete,
            bus_sample_sum=bus,target_sample_sum=target,
            bus_energy_in_power_unit_hours=bus*.25,target_energy_in_power_unit_hours=target*.25,
            target_to_bus_ratio=target/bus if bus>1e-9 else None,
            target_exceeds_bus_points=int((valid.truth>valid.bus).sum()),
            sum_interpretation='equal_15min_sample_sum; energy interpretation requires interval-mean semantics'))
    return records


def cadence(index):
    delta=pd.Series(pd.DatetimeIndex(index).sort_values().asi8).diff().dropna()/1e9
    counts=delta.value_counts().head(5)
    return [{'seconds':float(v),'count':int(n)} for v,n in counts.items()]


def window(frame,stamp):
    # Fixed diagnostic window, no lag scan or label-dependent window selection.
    return frame.loc[(frame.index>=stamp-pd.Timedelta(minutes=30)) &
                     (frame.index<stamp+pd.Timedelta(minutes=45))]


def write_csv(path,records,columns=None):
    pd.DataFrame(records,columns=columns).to_csv(path,index=False)


def audit(root,out,data_override=None,reference_override=None):
    root,out=root.resolve(),out.resolve()
    if out.exists() or out.is_relative_to(root):
        raise ValueError('choose a fresh output outside frozen experiment')
    p=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    if p['schema']!='v3_power_minloop/1' or sha(root/'protocol.json')!=(root/'protocol.sha256').read_text().strip():
        raise ValueError('minloop protocol changed')
    data=(data_override or Path(p['data_root'])).resolve()
    ref=(reference_override or Path(p['reference_root'])).resolve()
    if out.is_relative_to(data) or out.is_relative_to(ref):
        raise ValueError('output must be outside raw and reference roots')
    verify_files(root/'prepared',json.loads((root/'prepared/manifest.json').read_text(encoding='utf-8')))
    verify_files(data,p['raw_inputs'])
    for name in ['runtime_base.yaml','time_filters.json']:
        verify_files(ref,{name:p['reference_files'][name]})
    # New audit script is deliberately outside frozen source set. Imported legacy
    # functions must still match the local protocol; no source lock bypass.
    verify_files(ROOT,p['source_sha256'])
    from nilm.v3_runtime.common.logging import setup_logging
    from nilm.v3_runtime.pooled_task import _load_user_preprocessed
    from nilm.v3_runtime.data_io.discovery import scan_root
    from nilm.v3_runtime.data_io.csv_source import CsvBusLoader,CsvBranchLoader
    from nilm.v3_runtime.pipeline.user_config import load_time_filter_config,resolve_user_config
    from nilm.v3_runtime.common.schema import bus_total
    from nilm.v3_runtime.preprocess.clean import Cleaner
    from nilm.v3_runtime.preprocess.bus_health import audit_bus_sources,apply_active_power_polarity
    from nilm.v3_runtime.preprocess.normalize import apply_pt_ct,apply_branch_scale
    from nilm.v3_runtime.preprocess.align import resample_bus
    from nilm.v3_runtime.preprocess.target import build_target
    setup_logging()
    cfg=yaml.safe_load((ref/'runtime_base.yaml').read_text(encoding='utf-8'))
    tcfg=load_time_filter_config(ref/'time_filters.json')
    scans={s.user_key:s for s in scan_root(data/'trains','train') if s.ok}
    if not set(p['site_groups'])<=set(scans):
        raise ValueError('missing users, never silently drop')
    held={}
    for group in p['held_groups']:
        f=pd.read_csv(root/'prepared'/('hold_'+group+'.csv'),dtype={'user_key':str})
        for user,part in f[f.split=='test'].groupby('user_key',sort=False):
            if user in held or p['site_groups'][user]!=group:
                raise ValueError('held role duplication/mismatch')
            part=part.copy()
            part.index=pd.DatetimeIndex(pd.to_datetime(part.timestamp))
            held[user]=part
    if set(held)!=set(p['site_groups']):
        raise ValueError('incomplete held coverage')
    # No output directory is written until input manifest and roles are verified.
    out.mkdir(parents=True)
    day_rows,violations,raw_bus_rows,raw_branch_rows,bin_rows=[],[],[],[],[]
    sources={}
    for user in sorted(held):
        scan=scans[user]
        uc=resolve_user_config(user,tcfg)
        target_spec=uc.get('target_col') or cfg['pooled']['target_col']
        pre=_load_user_preprocessed(user,scan,uc,cfg,target_col_override=target_spec,stage='train')
        f=held[user]
        if not f.index.isin(pre['index']).all() or f.index.has_duplicates:
            raise ValueError('original scored timestamp coverage changed: '+user)
        if not np.allclose(pre['y_phys'].reindex(f.index).to_numpy(),f.truth.to_numpy(),rtol=1e-9,atol=1e-8):
            raise ValueError('original scored truth changed: '+user)
        canonical_bus=bus_total(pre['bus_al'])
        if not np.allclose(canonical_bus.reindex(f.index),f.bus,rtol=1e-9,atol=1e-8):
            raise ValueError('original scored bus changed: '+user)
        canonical_target=build_target(pre['branch_al'],pre['target_cols'])
        retained=pd.concat([canonical_bus.rename('bus'),canonical_target.rename('truth')],axis=1)
        # full retained canonical days before feature warmup filtering, and the
        # actual scoring domain are separate tables in one file, never double-counted.
        day_rows.extend(daily_table(retained,user,'canonical_quality_time_filtered_before_feature_warmup'))
        day_rows.extend(daily_table(f[['bus','truth']],user,'original_scored_rows'))
        bad=f[(f.truth>f.bus+f.cap*1e-6) | (f.truth < -f.cap*1e-6) | (f.bus < -f.cap*1e-6)]
        for stamp,row in bad.iterrows():
            violations.append(dict(user_key=user,timestamp=stamp.isoformat(),truth=float(row.truth),
                bus=float(row.bus),cap=float(row.cap),excess_over_cap=float(max(0.,row.truth-row.bus)/row.cap)))
        fmap=uc.get('bus_field_map') or cfg.get('bus_field_map')
        dcfg=cfg.get('data',{})
        raw_bus,bus_schema=CsvBusLoader().load(scan.bus_files,fmap,sentinels=dcfg.get('sentinel_values'),
            derive_phase_from_ptotal=bool(dcfg.get('derive_phase_from_ptotal',False)))
        raw_branch,branch_schema=CsvBranchLoader().load(scan.branch_files,sentinels=dcfg.get('sentinel_values'))
        pp=cfg.get('preprocess',{})
        cleaner=Cleaner(clip_negative=not bool(pp.get('allow_negative_power',False)),max_gap_interp=int(pp.get('max_gap_interp',2)))
        polarity=float(uc.get('bus_active_power_polarity',1.))
        policy=cfg.get('pooled',{}).get('bus_source_policy','audit')
        source,_=audit_bus_sources(apply_active_power_polarity(raw_bus,polarity),policy)
        cleaned=cleaner.transform(source.copy())
        bins,agg_record=resample_bus(cleaned,strategy=pp.get('agg_strategy'))
        bins=apply_pt_ct(bins,float(uc.get('pt_ratio',1.)),float(uc.get('ct_ratio',1.)))
        bins,_=audit_bus_sources(bins,policy)
        if not np.allclose(bus_total(bins).reindex(f.index),f.bus,rtol=1e-9,atol=1e-8):
            raise ValueError('native bus aggregation does not reproduce prepared bus: '+user)
        bc=cleaner.transform(raw_branch.copy())
        bc=apply_branch_scale(bc,float(uc.get('branch_scale',1.)))
        target=build_target(bc[pre['target_cols']],pre['target_cols'])
        if not np.allclose(target.reindex(f.index),f.truth,rtol=1e-9,atol=1e-8):
            raise ValueError('native branch cleaning does not reproduce prepared truth: '+user)
        native=pd.concat([bus_total(bins).rename('bus'),target.rename('truth')],axis=1)
        day_rows.extend(daily_table(native,user,'native_cleaned_before_time_quality_filters'))
        sources[user]=dict(target_cols=pre['target_cols'],bus_field_map=fmap,
            pt_ratio=float(uc.get('pt_ratio',1.)),ct_ratio=float(uc.get('ct_ratio',1.)),
            branch_scale=float(uc.get('branch_scale',1.)),bus_active_power_polarity=polarity,
            bus_source_policy=policy,bus_schema=bus_schema,branch_schema=branch_schema,
            bus_cadence=cadence(raw_bus.index),branch_cadence=cadence(raw_branch.index),aggregation=agg_record,
            bin_rule='pandas resample 15min default left-closed left-labeled [t,t+15min)',
            branch_value_semantics='unknown: instant versus interval mean cannot be inferred from cadence alone',
            raw_bus_scope='mapped values after field multipliers, BEFORE Cleaner/polarity/PTCT',
            raw_branch_scope='native pN values BEFORE Cleaner/branch_scale; no label interpolation to bus cadence',
            bus_files=[str(x.relative_to(data)) for x in scan.bus_files],
            branch_files=[str(x.relative_to(data)) for x in scan.branch_files],
            cleaner=dict(clip_negative=cleaner.clip_negative,max_gap_interp=cleaner.max_gap_interp))
        for stamp in bad.index:
            event=stamp.isoformat()
            for time,row in window(raw_bus,stamp).iterrows():
                raw_bus_rows.append(dict(user_key=user,event_time=event,sample_time=time.isoformat(),**{k:float(v) for k,v in row.items()}))
            for time,row in window(raw_branch[pre['target_cols']],stamp).iterrows():
                raw_branch_rows.append(dict(user_key=user,event_time=event,sample_time=time.isoformat(),**{k:float(v) for k,v in row.items()}))
            comparison=pd.concat([bus_total(bins).rename('bus'),target.rename('truth')],axis=1)
            for time,row in window(comparison,stamp).iterrows():
                bin_rows.append(dict(user_key=user,event_time=event,bin_time=time.isoformat(),
                    bus=float(row.bus),truth=float(row.truth),bin_close=(time+pd.Timedelta(minutes=15)).isoformat()))
    write_csv(out/'daily_energy.csv',day_rows)
    write_csv(out/'violations.csv',violations,['user_key','timestamp','truth','bus','cap','excess_over_cap'])
    write_csv(out/'raw_bus_neighborhood.csv',raw_bus_rows)
    write_csv(out/'raw_branch_neighborhood.csv',raw_branch_rows)
    write_csv(out/'canonical_neighborhood.csv',bin_rows)
    dump(out/'source_and_aggregation.json',sources)
    complete=[r for r in day_rows if r['complete']]
    def coverage_summary(name):
        rs=[r for r in complete if r['coverage']==name]
        return dict(complete_user_days=len(rs),days_target_sum_exceeds_bus_sum=sum(r['target_sample_sum']>r['bus_sample_sum'] for r in rs),
            zero_or_negative_bus_days=sum(r['bus_sample_sum']<=1e-9 for r in rs))
    report=dict(schema='v3_measurement_audit/1',additional_fits=0,users=len(held),unique_violation_rows=len(violations),
        all_scored_bus_truth_reproduced=True,all_native_aggregations_reproduced=True,
        protocol_sha256=sha(root/'protocol.json'),prepared_manifest_sha256=sha(root/'prepared/manifest.json'),
        raw_input_sha256=p['raw_inputs'],source_sha256=sha(Path(__file__)),coverage={name:coverage_summary(name) for name in sorted({r['coverage'] for r in day_rows})},
        semantics_status='unknown_requires_meter_or_export_definition; no lag search or timestamp edit performed',
        daily_ratio_caution='Sample sums are not proven energy measurements if native labels are instantaneous.',
        decision='No permission to resume C1/C2; no gate/model/state changes; no automatic candidate or threshold selection.')
    dump(out/'report.json',report)
    # No output is accepted if source bytes changed during the read-only audit.
    verify_files(data,p['raw_inputs'])
    verify_files(root/'prepared',json.loads((root/'prepared/manifest.json').read_text(encoding='utf-8')))
    files={x.name:sha(x) for x in sorted(out.iterdir()) if x.is_file()}
    dump(out/'upload_manifest.json',files)
    with zipfile.ZipFile(out/'measurement_evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in [*files,'upload_manifest.json']:
            z.write(out/name,name)
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--data-root',type=Path)
    cli.add_argument('--reference-root',type=Path)
    args=cli.parse_args()
    audit(args.root,args.out,args.data_root,args.reference_root)
