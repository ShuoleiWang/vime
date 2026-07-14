import sys
sys.path.insert(0, '/mnt/shared/aoshen/vime/projects/vime-pr286')
from vime.rollout.rm_hub.deepscaler import get_deepscaler_rule_based_reward
from vime.rollout.rm_hub.math_utils import grade_answer_verl
from vime.rollout.rm_hub.math_dapo_utils import compute_score as compute_score_dapo

label = '18'

# Case 1: think + boxed (ideal GLM-5.2 output)
r1 = '<think>Let me solve. 16-3-4=9, 9*2=18.</think>The answer is \\boxed{18}'
# Case 2: think + no boxed (model didn't format answer)
r2 = '<think>Solving step by step...</think>Answer: 18'
# Case 3: no think + boxed (model skipped thinking)
r3 = 'The answer is \\boxed{18}'
# Case 4: think + Answer: $ANSWER format (DAPO prompt style)
r4 = '<think>Computing...</think>\nAnswer: $18'

print('=== deepscaler ===')
for name, r in [('think+boxed', r1), ('think+no_boxed', r2), ('no_think+boxed', r3), ('think+Answer:', r4)]:
    print(f'  {name}: {get_deepscaler_rule_based_reward(r, label)}')

print('=== math (verl) ===')
for name, r in [('think+boxed', r1), ('think+no_boxed', r2), ('no_think+boxed', r3), ('think+Answer:', r4)]:
    print(f'  {name}: {1 if grade_answer_verl(r, label) else 0}')

print('=== dapo ===')
for name, r in [('think+boxed', r1), ('think+no_boxed', r2), ('no_think+boxed', r3), ('think+Answer:', r4)]:
    result = compute_score_dapo(r, label)
    print(f'  {name}: score={result["score"]} acc={result["acc"]} pred={result["pred"]}')
