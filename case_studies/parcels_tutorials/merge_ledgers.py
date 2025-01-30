from tinydb import TinyDB, Query
import os
os.chdir(os.path.dirname(__file__))

print(os.getcwd())
ids = set()
query = Query()
for ledger in ["ledgerv2.json", "ledgerv3.json"]:
    with TinyDB('ledger.json') as ndb:
        with TinyDB(ledger) as odb:
            for table_name in ['cost', 'timing']:
                otable = odb.table(table_name)
                ntable = ndb.table(table_name)
                for oentry in otable.all():
                    if ntable.get(query.id == oentry['id']) is None:
                        ntable.insert(oentry)
                        ids.add(oentry['id'])
print(f"merged {len(ids)} entries")
print("done")
