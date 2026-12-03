"""Publish per-observation repair evidence in the review gallery and CSV."""
from html.parser import HTMLParser
from pathlib import Path
from revise_observed_corpus import ROOT,rows,table

base=ROOT/'data/image_review';dest=base/'cut_review';native=base/'periodic_methane'
items=rows(dest/'pair_findings.csv')
recovered={r['pair']:r for r in rows(native/'paired_counts.csv')}
raw={r['pid']:r for r in rows(ROOT/'phase3b_core_pixel_metrics.csv')}
page=(dest/'index.html').read_text(encoding='utf8')
for r in items:
    p=r['pair'];key=p.split('__')[0];m=raw[key];q=recovered.get(p,{})
    n=int(q.get('restored',0))
    r['restored_native_map_samples']=n;r['restored_in_range_paired_samples']=q.get('restored_with_in_range_rgb_and_methane',0)
    r['raw_methane_max']=m['maximum'];r['raw_methane_saturation_fraction']=m['saturated_fraction']
    advice=[]
    if n:advice.append(f'Longitude repair restored {n:,} native map samples, including {int(r["new_globe_samples_after_wrap"]):,} newly covered pixels in this globe view.')
    if r['cutout_median_improved']=='True':
        a=float(r['median_difference_before']);b=float(r['median_difference_after'])
        advice.append(f'An overlap adjustment reduced median strip disagreement from {a:.1f} to {b:.1f} in the linked cutout. Use the adjusted view for display.')
    if int(r['largest_connected_flag_pixels'])>=1000:
        advice.append('A connected methane brightness flag covers at least 1,000 displayed pixels. Inspect the detector strips and flag map before interpreting its shape.')
    if float(m['saturated_fraction'])>0:
        advice.append(f'The original methane image contains samples at the detector product limit ({100*float(m["saturated_fraction"]):.3g}%).')
    if '12M00078' in p:advice.append('Only 1,048 of 528,467 bright map pixels have independent in-range candidates. Keep this source excluded.')
    if p.split('_')[2] in ('29M00045','29M00047'):
        advice.append('The paired projection shows cutouts within the footprint. The original colour strips and methane strip should be read separately here. Independent RGB detail cannot supply the missing methane value.')
    if not advice:advice.append('No source-backed repair demonstrated in this review. The common footprint still clips single-band coverage.')
    else:advice.append('Shared-footprint losses are recorded separately below.')
    decision=' '.join(advice);r['repair_assessment']=decision
    token='<h3>'+key+'</h3>';page=page.replace(token,token+'<p>'+decision+'</p>')
page=page.replace('<main>','<p><a href="pair_findings.csv">Download the per-pair evidence</a> | <a href="../periodic_methane/source_ledger.csv">Wrapped source strips</a> | <a href="../periodic_methane/verification.csv">Source verification</a> | <a href="../periodic_methane/changed_catalogue_footprints.csv">Catalogue coverage changes</a></p><main>')
table(dest/'pair_findings.csv',items)
(dest/'index.html').write_text(page,encoding='utf8')
print('Samples visible after repair:',sum(int(r['new_globe_samples_after_wrap']) for r in items),'Pairs with restored pixels visible:',sum(int(r['new_globe_samples_after_wrap'])>0 for r in items),'large brightness flag:',sum(int(r['largest_connected_flag_pixels'])>=1000 for r in items))
