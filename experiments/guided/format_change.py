from benchmark import prompt as pilot_prompt

def plain_prompt(case,kind):
    instructions={
      'PFA':'Use exactly two keys. Set "class" to "PFA". Set "action" to a JSON string containing an executable integer expression that maps state directly to q.',
      'CFA':'Use exactly two keys. Set "class" to "CFA". Set "objective" to a JSON string containing an executable immediate cost surrogate expression to minimize over feasible q.',
      'VFA':'Use exactly two keys. Set "class" to "VFA". Set "value" to a JSON string containing an executable approximate future cost expression in post-decision stock x.',
      'DLA':'Use exactly three keys. Set "class" to "DLA". Set "stage" to a JSON string containing an executable stage cost expression evaluated along a deterministic forecast trajectory. Set "horizon" to the integer 2, 3, or 4.'}
    original = pilot_prompt(case,kind)
    head,body = original.split('Output ONLY one JSON object:',1)
    return head+'Output ONLY one JSON object. '+instructions[kind]+'\n'+body.split('\n',1)[1]

