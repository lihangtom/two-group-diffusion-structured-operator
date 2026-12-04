from collections import Counter
from evidence import *
from v5_evidence import V5_ARMS,V5_PATHS,summary,histories,timing,family_mean
from booster_evidence import summary_tables


ASCII = {
    '–':r'\textendash{}', '−':r'\ensuremath{-}', '—':r'\textemdash{}',
    '‐':'-', '“':r'\textquotedblleft{}', '”':r'\textquotedblright{}',
    '’':"'", '\u00a0':'~', '×':r'\ensuremath{\times}', '±':r'\ensuremath{\pm}',
    '≤':r'\ensuremath{\le}', '≥':r'\ensuremath{\ge}',
    'č':r'{\v{c}}', 'á':r"{\'a}", 'ç':r'{\c{c}}', 'è':r'{\`e}',
}

ASCII['é']=r"{\'e}"



def ascii_tex(s):
    s=''.join(ASCII.get(c,c) for c in s)
    assert s.isascii(), Counter(c for c in s if not c.isascii())
    return s

def upload_table(s):
    return ascii_tex(s.replace('C / q: width / spectral rank', r'$C/r_{\rm spec}$: width / spectral rank'))

def tables(lang='en'):
    out={}
    def add(id,cols,rows):out[id]=(cols,rows)
    add('linear',['Arm','Params','Flux %','Adj. %','Power %','Strict','P50 ms'],[
        [a.split('_')[0],str(js(L/'protocol.json')['unit'][a]['real_scalars']) if i<5 else 'ref.',*[f'{lin(i)[k+"_mean"].mean():.3f}' for k in ('flux','adjoint','power')],f'{lin(i).strict.sum()}/9',span(select(L,'latency',arm=a).p50)] for i,a in enumerate(ARMS)])
    add('feedback',['Arm','Params','Flux %','Power %','Worst power %','Dual pcm','Bal. pcm','Strict*'],[
        [a,str(js(H/'dev_checks.json')['params'][a]),span(hot(a).u_mean,3),span(hot(a).power_mean,3),f'{hot(a).power_worst.max():.3f}',f'{hot(a).kbili_worst.max():.2f}',f'{hot(a).kbal_worst.max():.2f}',str(sum(hot(a,g).stretch.sum() for g in ('ordinary','asym','hard','power')))+'/12'] for a in F])
    add('solver',['Initial state','Schedule','Steps','P50 ms','P95 ms','Sum B1 / sum','Strict'],[
        [a,sc,span(z.outer_mean),span(z.ms_p50,1),span(z.ms_p95,1),span(z.B1_over_method_ms_total),str(int(z.strict.min()))+'/'+str(int(z.n.max()))] for a in ['B1','B2','F0','F1','F3'] for sc in ('Fixed','RebasedAdapt') for z in [solver(a,sc)]])
    can=select(H,'canonical_iaea_hfp',tag=[f'{a}_{s}' for a in F for s in range(3)])
    add('nominal',['Arm','Flux %','Power %','Dual pcm','Bal. pcm'],[[a]+[span(z[k],2) for k in ('u_mean','power_mean','kbili_worst','kbal_worst')] for a in F for z in [can[can.tag.str.match('^'+a+'_')]]])
    zh=lang=='zh';assert lang in ('en','zh')
    keys=registry()
    pair=lambda a,b: a if not zh else b
    train,dev=(js(S/(tag+'_manifest.json')) for tag in ('train','dev'))
    hdev=js(V/'dev_data.json')
    def row(en,cn,linear,hot):return [pair(en,cn),linear,hot]
    out['protocol']=(pair(['Symbol or criterion','Linear','Thermal feedback'],['符号或项目','线性扩散','热反馈平衡态']),[
        row('Mesh; active cells per group','网格；每群活跃单元','34 × 34; 964','68 × 68; 3,856'),
        row('C / q: width / spectral rank','C / q：通道宽度 / 谱秩','72 / 22','64 / 12'),
        row('u, w: forward / adjoint','u、w：正向 / 伴随',pair('Two groups each','各含快、热两群'),pair('Two groups; frozen hot adjoint','各含两群；固定热态截面的伴随')),
        row('P: power level; inlet offset','P：相对功率；入口温差',pair('Not applicable','不适用'),pair('0.5–1.5; −15 to +15 K','0.5–1.5；−15 至 +15 K')),
        row('Train: states / centres','训练：状态 / 母本',f"{train['states']:,} / {len(train['center_keys']):,}",f"{int(keys['trainstates']['value']):,} / {int(keys['trainmothers']['value']):,}"),
        row('Development states','开发状态数',f"{dev['states']:,}",str(hdev['states'])),
        row('Blind: states / centres','独立盲测：状态 / 母本',f"{int(keys['states']['value']):,} / {keys['mothers']['value']}",keys['thermalstates']['value']+' / '+keys['thermalmothers']['value']),
        row('Field gates: mean / worst','场门槛：平均 / 最坏',pair('u, w, power: <1% / <5%','正向、伴随、功率：<1% / <5%'),pair('u, power: ≤1% / ≤5%','正向、功率：≤1% / ≤5%')),
        row('Both k errors (pcm)','两种 k 误差（pcm）',pair('Mean <25; maximum <100','平均 <25；最坏 <100'),pair('Maximum <100','最坏 <100')),
        row('Additional criterion','附加条件',pair('All defined response signs correct','有定义的响应方向全部正确'),pair('Stretch: maximum bilinear <30 pcm','加严：双线性最坏 <30 pcm'))])
    out['protocol'][1].extend([
        row('Separate V5 blind: states / centres','V5 独立盲测：状态 / 母本',
            keys['v5_states']['value']+' / '+keys['v5_mothers']['value'],pair('Not part of V5','不纳入 V5')),
        row('V5 archived timing','V5 封存计时',pair('Batch 1; host to host','批量 1；主机到主机'),pair('Separate benchmark','另行计时'))])
    if zh:
        names={'Arm':'模型','Params':'参数量','Flux %':'正向通量 %','Adj. %':'伴随通量 %','Power %':'组件功率 %','Worst power %':'最坏功率 %','Dual pcm':'双线性 k (pcm)','Bal. pcm':'平衡 k (pcm)','Strict':'严格通过','Strict*':'加严通过','Initial state':'初值','Schedule':'调度','Steps':'平均外步数','P50 ms':'P50 (ms)','P95 ms':'P95 (ms)','Sum B1 / sum':'B1 总耗时比'}
        for name in ('linear','feedback','solver','nominal'):
            cols,rows=out[name]
            out[name]=([names[v] for v in cols],[['长程参考' if v=='ref.' else v for v in rr] for rr in rows])
    head=pair(['Arm','Train budget','Fields (%)','Worst P (%)','Fresh','VS / SIGN'],
              ['模型','训练预算','三场均值 (%)','最坏功率 (%)','新盲测','VS / SIGN'])
    rows=[]
    for arm,budget in zip(V5_ARMS,('24k','24k','24k','24k EMA','48k / dev',pair('Long run','长程参考'))):
        d=summary(arm);h=histories(arm)
        rows.append([arm,budget,' / '.join(family_mean(arm)),f'{d.power_worst.max():.3f}',
                     f'{d.strict.sum()}/9',f'{h.history_vs} / {h.history_sign}'])
    out['v5_accuracy']=(head,rows)
    head=pair(['Arm / path','P50 (ms)','P95 (ms)','CPU / path (P50)'],
              ['模型 / 路径','P50 (ms)','P95 (ms)','CPU / 路径（P50）'])
    out['v5_deployment']=(head,[[a+' / '+pair(e,{'eager':'Eager','graph':'静态图','graph_risk':'静态图及评分',
                          'scipy_splu_arpack':'SciPy 稀疏求解'}[e]),
                          *[f'{timing(a,e)[k].median():.3f}' for k in ('p50','p95','speedup_p50')]] for a,e in V5_PATHS])
    return out

def texval(s):
    return str(s).replace('_',r'\_').replace('%',r'\%').replace('<',r'\ensuremath{<}').replace('≤',r'\ensuremath{\leq}')

def tabtex(h,rows):
    return '\n'.join([r'\begin{tabular}{l'+'r'*(len(h)-1)+'}',r'\toprule',' & '.join(map(texval,h))+r' \\',r'\midrule',*[' & '.join(map(texval,r))+r' \\' for r in rows],r'\bottomrule',r'\end{tabular}'])+'\n'

def booster_tables():
    def cell(x):
        return x.replace('%',r'\%').replace('_',r'\_')
    def row(r):
        return ' & '.join(map(cell,r))+r' \\'
    return {k:'\n'.join([r'\begin{tabular}{@{}l'+'c'*(len(head)-1)+r'@{}}',
                          r'\toprule',row(head),r'\midrule',
                          *(row(r) for r in rows),r'\bottomrule',r'\end{tabular}'])+'\n'
            for k,(head,rows) in summary_tables().items()}

def verify_tables():
    rendered={k:upload_table(tabtex(h,rows)) for k,(h,rows) in tables().items()}
    rendered.update({k:ascii_tex(v) for k,v in booster_tables().items()})
    for k,txt in rendered.items():
        p=OUT/'tables'/('table_'+k+'.tex')
        assert p.read_text(encoding='ascii')==txt,k
    return len(rendered)
