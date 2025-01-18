from tinydb import TinyDB, Query

def update_ledger(ledger_file, id:str, M):
    # access the database we use for logging timing and cost
    db = TinyDB(ledger_file)        
    Entry = Query()
    # add the token usage
    table = db.table('cost')
    table.upsert({'id':id} | M.chatter.cost, Entry.id == id)
    # add the timing
    table = db.table('timing')
    table.upsert({'id':id} | M.timer.timings, Entry.id == id)                 