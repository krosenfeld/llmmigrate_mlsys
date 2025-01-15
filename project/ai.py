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
                 "content": "You assess diffs to assess whether they represent actual changes to the code and not just changes in formatting or comments. Respond with only 'yes' or 'no' and no other text."},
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