import sciris as sc
import aisuite as ai
import project

from tinydb import TinyDB, Query

__all__ = ['CompareCodeWStandard', 'logger']

# shorthands for different LLMs
MODELS = sc.odict({
    'codellama': 'ollama:codellama',
    'gpt-4o-mini': 'openai:gpt-4o-mini-2024-07-18',
    'gpt-4o': 'openai:gpt-4o-2024-08-06',
})


def fix_custom_id(s: str, replacement='-') -> str:
    # remove *.py
    s = s.replace(".py", "")
    
    tokens = s.split("_")
    pairs = []
    
    current_key = None
    current_value = None

    for token in tokens:
        if current_key is None:
            #
            # We have not yet begun building a new pair.
            # If this token has '.', it starts a new pair immediately.
            # The part before '.' is key, the rest is the start of the value.
            #
            if "." in token:
                key_part, value_part = token.split(".", 1)
                current_key = key_part
                current_value = value_part
            else:
                #
                # Edge-case: if there's no '.' at all, it can't form a valid "key.value" yet.
                # We'll treat this as the key, with an empty value so far.
                #
                current_key = token
                current_value = ""
        
        else:
            #
            # We already have a pair in progress.
            #
            if "." in token:
                # That means we just encountered the *next* pair!
                # First, store the old pair:
                pairs.append(f"{current_key}.{current_value}")
                
                # Then begin a new pair with this token
                key_part, value_part = token.split(".", 1)
                current_key = key_part
                current_value = value_part
            
            else:
                # No new '.', so this token is just more value
                # We replace the original underscore with `replacement`
                # by joining them with that character
                current_value = current_value + replacement + token
    
    # If something was in progress when we ran out of tokens, finalize it.
    if current_key is not None:
        pairs.append(f"{current_key}.{current_value}")

    # Finally, join all pairs with underscores
    return "_".join(pairs)

def parse_custom_id(custom_id: str, ignore_ids: list = [], fix_underscores:int = 0) -> dict:
    """
    Parse the custom_id string into a dictionary
    """
    if fix_underscores:
        custom_id = fix_custom_id(custom_id)

    custom_id_elements = custom_id.split("_")
    res = {}
    for custom_id_element in custom_id_elements:
        key, value = custom_id_element.split(".", 1)
        if key in ignore_ids:
            res[key] = value
            continue
        try:
            res[key] = float(value)
        except ValueError:
            res[key] = value
    return res

def get_compare_prompt(solution:str, diff1: str, diff2: str, reverse: int = 0) -> list:
    """ Get the compare preference prompt """
    messages = [{"role": "system", "content": project.prompts.COMPARE_SYSTEM_PROMPT}]
    if reverse:
        messages.append({"role": "user", "content": project.prompts.COMPARE_PREFERENCE_PROMPT.format(solution=solution, diff1=diff2, diff2=diff1)})
    else:
        messages.append({"role": "user", "content": project.prompts.COMPARE_PREFERENCE_PROMPT.format(solution=solution, diff1=diff1, diff2=diff2)})
    return messages

class Assessor(sc.prettyobj):
    db = None
    query = None

    def init_db(self, db_file:str, clean:int=False):
        # Load the database
        sc.makepath(db_file, makedirs=True)
        self.db = TinyDB(db_file)
        if clean:
            self.clean_db()
        self.query = Query()
        return
    
    def clean_db(self):
        self.db.drop_tables()
        return
    
    def check_entry(self, table, id:str):
        lookup = table.search(self.query.id == id)
        # check that we only have 1 entry
        assert (
            len(lookup) <= 1
        ), f"Multiple entries found for {id}"
        if len(lookup) == 1:
            return 1
        # add the new entry to the database
        table.insert({"id": id, "status": 0})
        return 0

class CompareCodeWStandard(Assessor):
    """ Compare code snippets with a standard """
    def __init__(self, standard_path:str, source1_path:str, source2_path: str, model='gpt-4o-mini'):
        self.standard_path = sc.makepath(standard_path)
        self.source1_path = sc.makepath(source1_path)
        self.source2_path = sc.makepath(source2_path)
        self.model = MODELS[model]
        return

    def compare(self, solution:str, snippet1:str, snippet2:str, reverse:int) -> int:
        """ Compare two code snippets """
        messages = get_compare_prompt(solution, snippet1, snippet2, reverse=reverse)
        client = ai.Client()
        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.0)
        return response
    
def assess_diff(diff, model='gpt-4o', **kwargs):
    messages = [{"role": "system", 
                 "content": "You assess diffs to assess whether they represent actual changes to the python code and not just changes in formatting, spacing, spelling, or comments. Respond with only 'yes' or 'no' and no other text."},
                 {"role": "user",
                  "content": """Here is the diff:\n<diff>{diff}\n Respond only with "yes" or "no" and no other text.""".format(diff=diff)}]
    client = ai.Client()
    kwargs = kwargs | {'temperature': 0.0}
    response = client.chat.completions.create(
        model=MODELS[model],
        messages=messages,
        max_tokens=5,
        **kwargs
    )
    if response.choices[0].finish_reason != 'stop':
        raise RuntimeWarning(f"Issue with completion: {response.choices[0].finish_reason}")
    return response.choices[0].message.content.strip().lower() == 'yes'

def logger(string, color='green', disable=False):
    """ Print with color """
    if not disable:
        printfunc = dict(
            default=print,
            red=sc.printred,
            green=sc.printgreen,
            blue=sc.printcyan,
            yellow=sc.printyellow
        )[color]
        printfunc(string)
    return