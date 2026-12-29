# Exploratory paired follow-up. Keep original trials intact. Only the response format instructions change.
from huggingface_hub import scan_cache_dir
cache_revisions = {repo.repo_id: sorted(v.commit_hash for v in repo.revisions) for repo in scan_cache_dir().repos if repo.repo_id in MODELS}
print('PUBLIC_MODEL_REVISIONS', json.dumps(cache_revisions),flush=True)
if 'pilot_prompt' not in globals():
    pilot_prompt = prompt

def plain_prompt(case,kind):
    instructions={
      'PFA':'Use exactly two keys. Set "class" to "PFA". Set "action" to a JSON string containing an executable integer expression that maps state directly to q.',
      'CFA':'Use exactly two keys. Set "class" to "CFA". Set "objective" to a JSON string containing an executable immediate cost surrogate expression to minimize over feasible q.',
      'VFA':'Use exactly two keys. Set "class" to "VFA". Set "value" to a JSON string containing an executable approximate future cost expression in post-decision stock x.',
      'DLA':'Use exactly three keys. Set "class" to "DLA". Set "stage" to a JSON string containing an executable stage cost expression evaluated along a deterministic forecast trajectory. Set "horizon" to the integer 2, 3, or 4.'}
    original = pilot_prompt(case,kind)
    head,body = original.split('Output ONLY one JSON object:',1)
    return head+'Output ONLY one JSON object. '+instructions[kind]+'\n'+body.split('\n',1)[1]

prompt = plain_prompt
try:
    plain_rows,plain_summary = run(MODELS,output='plain_outputs',batch_size=8)
finally:
    prompt = pilot_prompt
print('Plain format trials', len(plain_rows))
for x in plain_summary:
    print(x['model'], x['policy_class'], x['n'], x['structural_valid_n'], x['executable_feasible_n'], x['within_10pct_optimal_n'])
print('PLAIN_RECORDS',json.dumps(plain_rows,separators=(',',':'),ensure_ascii=True))
print('PLAIN_ENV',(pathlib.Path('plain_outputs')/'manifest.json').read_text())