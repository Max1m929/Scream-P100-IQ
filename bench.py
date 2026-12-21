"""Run against the loopback server. Record actual fresh/cached tokens and timings."""
import argparse,json,os,time,urllib.request as u
ap=argparse.ArgumentParser()
ap.add_argument('--port',type=int,default=8099)
ap.add_argument('--records',type=int,default=1000)
a=ap.parse_args()
h=[]
for q,want in [('Ticket R716. '+' archive record data.'*a.records+' Return only the ticket code from the start.','R716'),('Return only the digits of that ticket.','716')]:
    h.append(dict(role='user',content=q))
    body=dict(model='scream-iq',messages=h,temperature=0,seed=71,max_tokens=512,reasoning_effort='low',stream=False)
    t=time.monotonic()
    req=u.Request(f'http://127.0.0.1:{a.port}/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+os.environ['IQ_API_KEY']})
    with u.build_opener(u.ProxyHandler({})).open(req,timeout=1800) as response:d=json.load(response)
    c=d['choices'][0];m=c['message'];stats=d['timings']
    print(json.dumps(dict(seconds=round(time.monotonic()-t,3),finish=c['finish_reason'],answer=m.get('content'),timings=stats)))
    if c['finish_reason']!='stop' or (m.get('content') or '').strip()!=want:raise SystemExit('answer mismatch')
    if len(h)>1 and stats['cache_n']<=0:raise SystemExit('missing prefix reuse')
    h.append(m)
