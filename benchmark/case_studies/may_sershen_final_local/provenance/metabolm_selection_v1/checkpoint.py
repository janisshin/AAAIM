"""SQLite FULL/WAL attempt journal. Invalid responses are completed outcomes."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def request_key(r):
    return canonical([r['configuration_id'],r['model_id'],r['reaction_id']])


@contextlib.contextmanager
def exclusive(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    stream=path.open('a+b')
    stream.seek(0,2)
    if stream.tell()==0:
        stream.write(b'0');stream.flush();os.fsync(stream.fileno())
    stream.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        stream.close();raise RuntimeError('another runner holds the checkpoint lock')
    try:
        yield
    finally:
        stream.seek(0)
        if os.name=='nt':
            msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
        else:
            fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
        stream.close()


class Store:
    def __init__(self,path,identity,requests):
        self.expected={}
        for r in requests:
            k=request_key(r)
            clean={a:b for a,b in r.items() if a!='request_sha256'}
            if k in self.expected or digest(clean)!=r['request_sha256']:
                raise ValueError('duplicate request identifier or request hash mismatch')
            self.expected[k]=r['request_sha256']
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(str(path),timeout=5)
        self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL')
        if self.db.execute('PRAGMA integrity_check').fetchone()[0]!='ok':
            raise ValueError('corrupted checkpoint')
        self.db.execute('CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT, hash TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, request_hash TEXT, state TEXT, payload TEXT, hash TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, payload TEXT, hash TEXT)')
        current=self.db.execute('SELECT payload,hash FROM meta').fetchone()
        if current:
            if digest(json.loads(current[0]))!=current[1] or json.loads(current[0])!=identity:
                raise ValueError('configuration/checkpoint identity mismatch')
        else:
            self.db.execute('INSERT INTO meta VALUES(1,?,?)',(canonical(identity),digest(identity)));self.db.commit()
        previous='';self.latest_events={}
        for expected_id,(i,payload,h) in enumerate(self.db.execute('SELECT id,payload,hash FROM events ORDER BY id'),1):
            event=json.loads(payload)
            if i!=expected_id or digest(event)!=h or event['previous']!=previous:
                raise ValueError('corrupted attempt history')
            previous=h
            self.latest_events[event['key']]=event['event']
        self.verify()

    def verify(self):
        for k,h,state,payload,checksum in self.db.execute('SELECT * FROM responses'):
            if k not in self.expected or self.expected[k]!=h:
                raise ValueError('stored request hash or population mismatch')
            if state not in {'started','responded','interrupted','completed'} or digest(json.loads(payload))!=checksum:
                raise ValueError('corrupted checkpoint record')
            last=self.latest_events.get(k)
            if last!=state and not (state=='completed' and last=='resolved_as_generation_failure'):
                raise ValueError('checkpoint state/history mismatch')
        return True

    def event(self,event):
        last=self.db.execute('SELECT hash FROM events ORDER BY id DESC LIMIT 1').fetchone()
        event={**event,'previous':last[0] if last else '', 'time_unix':time.time()}
        self.db.execute('INSERT INTO events(payload,hash) VALUES(?,?)',(canonical(event),digest(event)))
        self.latest_events[event['key']]=event['event']

    def status(self):
        return {s:n for s,n in self.db.execute('SELECT state,count(*) FROM responses GROUP BY state')}

    def uncertain(self):
        return [k for k, in self.db.execute("SELECT key FROM responses WHERE state IN ('started','interrupted')")]

    def captured(self,r):
        row=self.db.execute("SELECT payload FROM responses WHERE key=? AND state='responded'",(request_key(r),)).fetchone()
        return json.loads(row[0]) if row else None

    def capture(self,r,payload):
        k=request_key(r)
        old=self.db.execute('SELECT state,payload FROM responses WHERE key=?',(k,)).fetchone()
        if not old or old[0]!='started':
            raise ValueError('cannot capture response without a started attempt')
        payload={**payload,'attempt_started_record':json.loads(old[1]),'request_sha256':r['request_sha256']}
        with self.db:
            self.db.execute('UPDATE responses SET state=?,payload=?,hash=? WHERE key=?',('responded',canonical(payload),digest(payload),k))
            self.event({'event':'responded','key':k,'raw_result_sha256':digest(payload)})

    def completed(self,r):
        row=self.db.execute('SELECT state FROM responses WHERE key=?',(request_key(r),)).fetchone()
        return bool(row and row[0]=='completed')

    def start(self,r):
        k=request_key(r)
        old=self.db.execute('SELECT state,payload FROM responses WHERE key=?',(k,)).fetchone()
        if old and old[0] not in {'started','interrupted'}:
            raise ValueError('duplicate attempt forbidden')
        payload={'key':k,'request_sha256':r['request_sha256'],'started_unix':time.time()}
        if old:
            previous=json.loads(old[1])
            # Preserve the complete prior attempt, including repeated interruptions.
            payload['previous_interrupted_attempt']=previous
        with self.db:
            if old:
                self.event({'event':'interrupted_attempt_preserved','key':k,
                    'previous_state':old[0],'original_record':previous,
                    'recovery_policy':'regenerate_only_without_durable_response'})
                self.db.execute('UPDATE responses SET state=?,payload=?,hash=? WHERE key=?',
                    ('started',canonical(payload),digest(payload),k))
            else:
                self.db.execute('INSERT INTO responses VALUES(?,?,?,?,?)',(k,r['request_sha256'],'started',canonical(payload),digest(payload)))
            self.event({'event':'started','key':k,'request_sha256':r['request_sha256']})

    def finish(self,r,payload,state='completed'):
        k=request_key(r)
        old=self.db.execute('SELECT state,payload FROM responses WHERE key=?',(k,)).fetchone()
        if not old or old[0] not in {'started','responded'}:
            raise ValueError('attempt is not newly started')
        original=json.loads(old[1])
        payload={**payload,'attempt_started_record':original.get('attempt_started_record',original),'request_sha256':r['request_sha256']}
        with self.db:
            self.db.execute('UPDATE responses SET state=?,payload=?,hash=? WHERE key=?',(state,canonical(payload),digest(payload),k))
            self.event({'event':state,'key':k,'result_sha256':digest(payload)})

    def resolve_as_failure(self,k,reason):
        if not reason.strip():
            raise ValueError('documented recovery reason required')
        row=self.db.execute('SELECT state,payload FROM responses WHERE key=?',(k,)).fetchone()
        if not row or row[0] not in {'started','interrupted'}:
            raise ValueError('no interrupted/started attempt to resolve')
        original=json.loads(row[1])
        payload={'original_interrupted_record':original,'recovery_reason':reason,
            'request_sha256':self.expected[k],'raw_response':None,'generation_success':False,
            'strict':{'status':'technical_failure','primary_failure':'generation','generation_success':False,
                'parsing_success':None,'schema_compliant':None,'semantic_compliant':None,'parsed':None},
            'recovery_policy':'explicit_finalize_as_failure_without_retry'}
        with self.db:
            self.db.execute('UPDATE responses SET state=?,payload=?,hash=? WHERE key=?',('completed',canonical(payload),digest(payload),k))
            self.event({'event':'resolved_as_generation_failure','key':k,'reason':reason,'original_record_sha256':digest(original)})

    def close(self):
        self.db.close()


def process(store,requests,infer,validate,stop_file=None):
    for i,r in enumerate(requests):
        if stop_file and Path(stop_file).exists():
            break
        if store.completed(r):
            continue
        result=store.captured(r)
        if result is None:
            store.start(r)  # durable before calling any inference
            try:
                result=infer(r)
            except KeyboardInterrupt:
                store.finish(r,{'raw_response':None,'generation_success':False,'error':'KeyboardInterrupt'},'interrupted')
                raise
            except Exception as exc:
                result={'raw_response':None,'generation_success':False,'error':type(exc).__name__+': '+str(exc),'runtime_failure':True}
            store.capture(r,result)  # durable raw output before parsing/diagnostics
        outcome=validate(r,result)
        store.finish(r,{**result,**outcome})
        print(canonical({'processed_position':i+1,'total':len(requests),'completed':store.status().get('completed',0),
            'configuration_id':r['configuration_id'],'model_id':r['model_id'],'reaction_id':r['reaction_id'],'status':outcome['strict']['status']}),flush=True)
        if result.get('runtime_failure'):
            raise RuntimeError('runtime failure preserved; stop and review before resuming remaining requests')
