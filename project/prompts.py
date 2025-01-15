COMPARE_SYSTEM_PROMPT = """You an expert in codeing and assess coding changes, presented as diffs, to see how close they are to a desired solution.  You respond with only "1" or "2" and no other text."""

COMPARE_PREFERENCE_PROMPT = """
I have two diffs for you to compare to a desired solution diff.

<desired diff>:
```
{solution}
```

<diff 1>:
```
{diff1}
```

<diff 2>:
```
{diff2}
```

Can you tell me which diff is closest to the desired solution diff? I am only interested in changes to the code and not changes in comments. 
Please answer with only "1" or "2" and no other text."""