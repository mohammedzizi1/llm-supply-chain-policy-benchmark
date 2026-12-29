from pathlib import Path
from html import escape as esc
import csv,json,collections
root=Path(__file__).resolve().parent
g=root/'generation'
def rows(f,src=g):
    with (src/f).open() as stream:return list(csv.DictReader(stream))
def table(head,data):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(str(n))+'</th>' for n in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(str(n))+'</td>' for n in r)+'</tr>' for r in data)+'</tbody></table></div>'
def fmt(n,d):
    return f'{int(n)} / {int(d)}  ({100*int(n)/int(d):.1f}%)'
def mod(m):
    return m.split('/')[-1].replace('-Instruct','') if m!='ALL' else 'All three models'
def p(x):return f'{100*float(x):.1f}%'
def ct(x):return f'{int(x)}'
def txt(a):return esc(str(a))
style="""*{box-sizing:border-box}html{background:#f2f4f3;color:#122c37;font:16px/1.55 system-ui,Arial,sans-serif;font-variant-numeric:tabular-nums}body{max-width:1030px;margin:auto;padding:35px 38px 75px}header{border-top:5px solid #006859;padding-top:16px;font-size:12px;letter-spacing:1.5px;font-weight:700;color:#006859;text-transform:uppercase}h1,h2{font-family:Georgia,serif;line-height:1.1;font-weight:500;letter-spacing:-.03em}h1{font-size:clamp(36px,5vw,55px);margin:22px 0 15px}h2{font-size:32px;margin:12px 0 16px}h3{font-size:18px}p{max-width:86ch;margin:10px 0 15px}.intro{font-size:19px}.idx{color:#006859;text-transform:uppercase;font-size:12px;font-weight:650;letter-spacing:1.1px;margin-top:34px;border-top:1px solid #9db7b2;padding-top:20px}.scroll{overflow:auto;margin:22px 0 17px}table{width:100%;border-collapse:collapse;font-size:15px;white-space:nowrap;background:white}td,th{text-align:right;padding:12px 13px;border-bottom:1px solid #d9e2df}td:first-child,th:first-child{text-align:left}th{font-weight:560;background:#153843;color:white;font-size:14px}td:first-child{font-weight:610}tbody tr:hover{background:#dff1eb}small,.fine{color:#405b65;font-size:14px}a{color:#006454}details{background:white;border-bottom:1px solid #d9e2df;padding:10px 14px}summary{cursor:pointer;font-weight:580;font-size:14px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f5f4;padding:14px;font:13px/1.5 monospace}aside{background:#ddede6;border-left:4px solid #006859;padding:16px 21px;max-width:90ch}section{margin-top:20px}footer{margin-top:28px;font-size:14px;border-top:1px solid #aac0bf;padding-top:16px}nav{display:flex;flex-wrap:wrap;gap:8px 24px;font-size:14px;margin-top:22px}@media(max-width:640px){body{padding:18px 12px}h2{font-size:28px}td,th{padding:10px 8px}}@media print{body{padding:0}details,nav{display:none}h2,.idx{break-after:avoid}.scroll{overflow:visible}table,aside{break-inside:avoid}td,th{font-size:10px;padding:7px}html{background:white}}"""
openrows=rows('classification.csv')
summary=openrows[0]
primary=rows('comparison.csv')
reversal=rows('label_comparison.csv')
coded=rows('coded_proposals.csv')
classes=['PFA','CFA','VFA','DLA','HYBRID','OTHER','UNCLEAR','DISAGREE']
clabels=['Direct rule (PFA)','Immediate cost (CFA)','Future value (VFA)','Lookahead (DLA)','Hybrid','Other','Unclear','Reviewer disagreement']
menu=rows('by_best_rule.csv')[:4]
def area(n,target,title,label):
    return f'<div class="idx" id="{target}">{n} &nbsp; / &nbsp; {label}</div><h2>{title}</h2>'
html=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>How small language models choose inventory policies</title><style>{style}</style></head><body>
<header>Supply chain experiments &nbsp; / &nbsp; 29 December 2026</header>
<h1>How small language models choose inventory policies</h1>
<p class="intro">Given problem data and four policy descriptions, the models selected the cheapest rule in <b>46 of 192 choices (24.0%)</b>. That is close to the 25% expected from uniform random choice. Across all 48 model and case combinations, none selected the same rule in all four orderings.</p>
<p>We tested Qwen2.5-0.5B, Qwen2.5-1.5B and SmolLM2-1.7B, using the instruction-tuned versions on a free Google Colab T4. All problems were synthetic single-item systems covering retail inventory, production backlogs or scheduled packaging returns. No training occurred.</p>
<nav><a href="#generate">Proposals</a><a href="#select">Policy selection</a><a href="#letter">Label check</a><a href="#cost">Transfer to new cases</a><a href="#evidence">Raw answers</a></nav>"""
html+=area('01','generate','What did the models propose on their own?','72 open prompts')
html+='<p>Each model received the same 12 cases twice. One prompt requested a procedure in words. The other requested pseudocode. Both left the choice of method open. Neither supplied a solver, a list of policies or a class name.</p>'
html+=table(['Mechanism','In words','Pseudocode','All proposals'],[[label,fmt(openrows[1][k],36),fmt(openrows[2][k],36),fmt(summary[k],72)] for k,label in zip(classes,clabels)])
html+=f"""<p>Two AI reviews, blinded to model and case IDs, agreed on {72-int(summary['DISAGREE'])} of 72 answers. Only matching judgments count toward a class. The labels identify a proposed decision mechanism. For example, R10, R15 and R42 compared current costs but retained the highest one. Class membership alone says little about correctness.</p><p class="fine">The original 256-token limit cut off 54 answers. Repeating all 72 prompts with a 768-token limit left {summary['truncated']} at the cap. The table uses the longer responses once each. Model-based judgments may share errors. Unclear text and disagreements remain visible.</p>"""
html+=area('02','select','Which rule would cost least?','16 new cases · 4 answer orders per case')
html+='<p>We evaluated four analyst-written rules over every demand branch, then asked the models to select among them. Each rule won four cases. The same four choices appeared in four cyclic orders per case. A model always choosing the first option would score exactly 25%.</p>'
html+=table(['Choice task','Correct','Case bootstrap 95% interval'],[[label,fmt(r['correct'],r['n']),f"{float(b['lower_95']):.1f}% to {float(b['upper_95']):.1f}%"] for label,r,b in zip(['Descriptions only','Descriptions and costs','Costs only'],primary[:3],rows('case_bootstrap.csv')[:3])])
html+='<p>Adding expected costs improved accuracy by 1.6 percentage points. A paired case bootstrap placed the change between −2.6 and +5.2 points. Numeric comparison alone was also difficult. These tasks cannot isolate supply chain reasoning from numerical comparison and answer-order effects.</p>'
html+='<h3>Selection by class when costs were hidden</h3>'
html+=table(['Representative rule','Share of all choices','Correct when cheapest'],[[clabels[i],fmt(primary[0][classes[i]],192),fmt(r['correct'],48)] for i,r in enumerate(menu)])
html+='<p class="fine">The first percentage counts how often a rule was selected. The second measures how often the model picked a rule on the cases where it won. The four proxies were a high-demand order target, immediate expected cost minimization, a linear stock value correction, and three-period planning with mean demand. A single rule cannot represent the full range within a class.</p>'
html+=area('03','letter','Did the answer label affect the choice?','192 paired diagnostic choices')
html+='<p>We kept each description in the same position and relabeled the four options from A–B–C–D to D–C–B–A. Scores use the highest next-token logit among A through D.</p>'
html+=table(['Model','Repeated letter','Kept same policy','Correct after reversal'],[[mod(r['model']),fmt(r['same_letter'],r['n']),fmt(r['same_policy'],r['n']),fmt(r['correct_2'],r['n'])] for r in reversal[1:]+reversal[:1]])
html+=f"""<p>Qwen2.5-0.5B chose A in all 64 original description-only prompts. After reversal, it chose A in {reversal[-1]['A']} and D in {reversal[-1]['D']} of 64 prompts. A now refers to the last option and D to the first. The instruction introducing the permitted letters was unchanged.</p>"""
html+=area('04','cost','Do the original formulas keep working?','90 fresh cases · 2,040 replays')
xfer=root/'transfer'
byclass={r['kind']:r for r in rows('by_kind.csv',xfer)}
html+='<p>For each of the 68 responses that ran in the earlier guided experiment, we held its formula fixed and evaluated it on 30 new cases from the same family. The comparison policy minimizes the true expected cost of the current period. All 2,040 replays made feasible decisions.</p>'
html+=table(['Original class','Responses','Within 10% of optimum','Beat one-period policy'],[[k,r['n_candidates'],fmt(r['near_n'],r['pairs']),fmt(r['win_n'],r['pairs'])] for k in classes[:4] for r in [byclass[k]]])
html+='<p>The formulas beat the one-period policy in 120 comparisons (5.9%). The three future-value formulas tied it every time. The built-in optimizer made the decisions because the added terms did not vary with the order quantity. The replays share cases and include duplicate answers.</p>'
html+=area('05','confirm','The apparent savings did not replicate','400 additional production cases')
html+='<p>One repeated four-period Qwen2.5-1.5B lookahead formula initially lowered mean cost by 1.25% on 30 production cases. We kept the expression fixed and tested 100 new cases from each of four demand and cost profiles.</p>'
html+=table(['Policy','Mean cost','Within 10% of optimum'],[['One-period policy','105.47','214 / 400 (53.5%)'],['Four-period planner with true stage costs','107.55','98 / 400 (24.5%)'],['Four-period planner with model formula','108.56','72 / 400 (18.0%)']])
html+='<aside>The model formula cost <b>2.93% more</b> on average than the one-period policy. The 95% paired bootstrap interval went from 0.47% to 5.37% higher. The effect varied by profile, from a 12.30% reduction to a 26.77% increase. These figures describe this simulator and case mix.</aside>'
html+=area('06','evidence','Inspect the proposals','Longer responses · reviewer notes')
html+='<p>Expand any row to see the exact question, generated text and the two classification judgments. Case names and model names were reattached after review.</p>'
tasks=json.loads((g/'prompts.json').read_text())
for r in sorted(coded,key=lambda x:(x['arm'],x['model'],x['case'])):
    title=' · '.join([r['blind_id'],mod(r['model']),r['case'].replace('_',' '),r['arm'],r['label']])
    html+='<details><summary>'+txt(title)+'</summary><h3>Prompt</h3><pre>'+txt(tasks[int(r['prompt_id'])]['prompt'])+'</pre><h3>Model response</h3><pre>'+txt(r['text'])+'</pre>'
    for name in ['a','b']:html+='<p><b>Review '+name.upper()+' · '+txt(r['coder_'+name])+'</b> &nbsp; '+txt(r['reason_'+name])+'</p>'
    if r['limit']=='True':html+='<p>Reached the 768-token cap.</p>'
    html+='</details>'
html+='''<footer><p>All calculations are descriptive. The cases for the four-way choice were selected to balance the winning rules, and each class was represented by one hand-coded policy. The bootstrap resampled whole cases within winning class. The results do not measure the proportion of all possible decisions covered by the taxonomy.</p>
<a href="https://warrenpowell.org/computational-stochastic-optimization/">Powell’s policy framework</a></footer></body></html>'''
(root/'Policy_Choice_Results.html').write_text(html,encoding='utf-8')
