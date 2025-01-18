COMPARE_SYSTEM_PROMPT = """You a software engineer who is presented code changes as diffs. Your task is to compare two codes and indicate which bests captures a specific, desired edit. It is OK if they contain code that is unrelated to the desired code edit - you are interested only in how well the proposed changes capture the desired change. To indicate your preference, you respond with only "1" or "2" and no other text."""

COMPARE_PREFERENCE_PROMPT = """
Below is a desired edit in diff form, I also have two diffs for you to choose which captures the desired edit best:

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
Can you tell me which diff is closest to the desired edit diff? I am only interested in changes to the code and not changes in comments or formatting.
Please answer with only "1" or "2" and no other text."""