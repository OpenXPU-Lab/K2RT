# SPDX-License-Identifier: Apache-2.0
"""Content-addressed online proposals in the same SQLite transaction as the MAIN50 queue."""
import hashlib,json,time,re

def require(ok,label):
    if not ok: raise ValueError(label)

def dump(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)

def seal(x):
    return hashlib.sha256(dump(x).encode()).hexdigest()

def setup(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS synth53(
        k TEXT PRIMARY KEY, shape TEXT UNIQUE NOT NULL, recipe TEXT NOT NULL,
        proposal TEXT NOT NULL, state TEXT NOT NULL, attempts INTEGER DEFAULT 0,
        image TEXT, pin TEXT, result TEXT, started REAL NOT NULL, ended REAL,
        prev TEXT NOT NULL, digest TEXT UNIQUE NOT NULL);
    CREATE UNIQUE INDEX IF NOT EXISTS soloIR53 ON synth53((1)) WHERE state!='closed';
    CREATE UNIQUE INDEX IF NOT EXISTS measuredIR53 ON synth53(image) WHERE state='admitted';
    """)

def active(db):
    return db.execute("select rowid,* from synth53 where state!='closed'").fetchone()

def journal(db,seed):
    prior=seed
    for row in db.execute("select rowid,* from synth53 order by rowid"):
        val=json.loads(row['proposal'])
        require(row['prev']==prior and seal([prior,row['recipe'],val])==row['digest'],'proposal seal')
        require(row['k']==val['key'] and row['shape']==val['structure'],'proposal identity')
        if row['state']=='closed':
            result=json.loads(row['result'])
            require(result['hash']==seal([row['digest'],result['observation']]),'measurement seal')
            prior=result['hash']
            yield val,result['observation'],prior
        else:
            require(row['result'] is None and row['state'] in ('building','admitted'),'pending state')

def birth(db,recipe,choice,prev):
    key=choice['key']
    require(re.fullmatch('[a-z0-9_-]{3,60}',key),'child key')
    with db:
        db.execute("BEGIN IMMEDIATE")
        r=db.execute("select result from synth53 order by rowid desc limit 1").fetchone()
        require(not r or r[0] and json.loads(r[0])['hash']==prev,'stale generation')
        db.execute("""insert into synth53(k,shape,recipe,proposal,state,started,prev,digest)
          values(?,?,?,?,'building',?,?,?)""",(key,choice['structure'],recipe,dump(choice),time.time(),prev,seal([prev,recipe,choice])))
    return active(db)

def change(db,sql,*args):
    require(db.execute(sql,args).rowcount==1,'stale state transition')

def begin_build(db,r):
    with db:
        change(db,"update synth53 set attempts=attempts+1 where k=? and state='building' and attempts<2",r['k'])

def matches(t,key):
    if t['family']=='qsa-m1':return t['candidate']==key+'-real-513'
    return t['candidate'].endswith(key)

def admit(db,r,pin,task,image):
    key=r['k']
    require(matches(task,key) and task['images'].count(image)==1,'package identity')
    spec=dump(task)
    job=hashlib.sha256((pin+spec).encode()).hexdigest()
    with db:
        change(db,"update synth53 set state='admitted',image=?,pin=? where k=? and state='building' and attempts between 1 and 2",
               image,pin,key)
        db.execute("insert into jobs(id,pkg,pin,spec,stage,state) values(?,?,?,?,'quick','queued')",(job,'native52-'+key,pin,spec))
    return active(db)

def jobs(db,r):
    rows=list(db.execute('select rowid,* from jobs where pkg=? order by rowid',('native52-'+r['k'],)))
    require(r['state']=='admitted' and 1<=len(rows)<=2,'job count')
    for i,j in enumerate(rows):
        require(j['spec']==rows[0]['spec'] and j['pin']==r['pin'] and j['stage']==('fine' if i else 'quick'),'stage binding')
        require(j['id']==hashlib.sha256((j['pin']+j['spec']).encode()).hexdigest()+'f'*i,'job seal')
        t=json.loads(j['spec'])
        require(t['images'].count(r['image'])==1 and matches(t,r['k']),'task changed')
        require(j['state']=='pass' or (i==len(rows)-1 and j['state']=='queued'),'unknown retirement')
    require((rows[0]['reason']=='refine')==(len(rows)==2),'promotion gap')
    return rows

def close(db,r,observation):
    if observation['status']=='measured':
        require(all(j['state']=='pass' for j in jobs(db,r)),'stage incomplete')
    else:
        require(r['state']=='building' and observation['status'] in ('duplicate','compile-rejected'),'invalid negative result')
    result=dump(dict(observation=observation,hash=seal([r['digest'],observation])))
    with db:
        change(db,"update synth53 set state='closed',result=?,ended=? where k=? and state=? and digest=?",
               result,time.time(),r['k'],r['state'],r['digest'])
