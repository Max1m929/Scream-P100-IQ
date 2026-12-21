"""Frozen German reasoning cases. Answers are separate from prompt inputs."""
from itertools import permutations, product, combinations
import hashlib,json
from pathlib import Path
out=Path(__file__).parent
questions=[];keys={}
def add(name,q,ans):
    questions.append(dict(id=name,prompt=q+' Antworte nur mit einem JSON-Objekt ohne Markdown.'))
    keys[name]=ans
def solve(n):
    hits=[]
    for p in permutations('ABCDEFGH'):
        a,b,c,d,e,f,g,h=map(p.index,'ABCDEFGH')
        if a<c and h<b and abs(e-c)==2 and g<f and b==d+2 and abs(a-h)>1 and f==a+3 and e<d and g<c and (not n or c<h):
            hits.append(''.join(p))
    return hits
for n in [0,1]:
    hits=solve(n);assert hits
    add('order'+str(n),'A bis H werden je einmal auf acht aufeinanderfolgende Plätze verteilt. A vor C, H vor B, E und C mit genau einem Platz dazwischen, G vor F, B genau zwei Plätze nach D, A und H nicht benachbart, F genau drei Plätze nach A, E vor D, G vor C.'+(' Außerdem C vor H.' if n else '')+' Wie viele Reihenfolgen sind möglich? Gib anzahl, erste und letzte (lexikografisch als Zeichenketten) an.',dict(anzahl=len(hits),erste=min(hits),letzte=max(hits)))
for k in [3,4,5]:
    hits=[]
    for bits in product([0,1],repeat=8):
        a,b,c,d,e,f,g,h=bits
        if sum(bits)==k and (not a or b!=c) and (d==(e and not f)) and (g!=h) and b+c+e==2 and (not g or a) and (not c or not h) and (not f or b):
            hits.append({x for x,v in zip('ABCDEFGH',bits) if v})
    add('switch'+str(k),f'Genau {k} der Schalter A bis H sind an. Wenn A an ist, ist genau einer von B und C an. D ist genau dann an, wenn E an und F aus ist. Genau einer von G und H ist an. Genau zwei von B,C,E sind an. G an erfordert A an. C und H dürfen nicht beide an sein. F an erfordert B an. Gib anzahl der Lösungen, immer_an und immer_aus als alphabetische Zeichenketten an. Bei Widerspruch beide Zeichenketten leer.',dict(anzahl=len(hits),immer_an=''.join(sorted(set.intersection(*hits))) if hits else '',immer_aus=''.join(sorted(set('ABCDEFGH')-set.union(*hits))) if hits else ''))
for budget in [16,19,21]:
    cost=[5,4,6,3,7,4,5,2,6];value=[10,8,15,7,19,9,13,4,16]
    ok=[]
    for bits in product([0,1],repeat=9):
        a,b,c,d,e,f,g,h,i=bits
        if c>a or e>b or e>d or i>f or g+h>1 or a+b<1 or d+f>1:continue
        price=sum(x*y for x,y in zip(cost,bits))
        if price<=budget:ok.append((sum(x*y for x,y in zip(value,bits)),price,''.join(x for x,y in zip('ABCDEFGHI',bits) if y)))
    v,p,n=min(ok,key=lambda row:(-row[0],row[1],row[2]))
    add('budget'+str(budget),f'Wähle jedes Modul A bis I höchstens einmal. Kosten in dieser Reihenfolge {cost}, Nutzen {value}. Budget {budget}. C benötigt A, E benötigt B und D, I benötigt F. G und H schließen sich aus, ebenso D und F. Mindestens eines aus A und B muss dabei sein. Maximiere Gesamtnutzen, dann minimiere Kosten, dann wähle die lexikografisch erste alphabetische Modulfolge. Gib module als Zeichenkette, kosten und nutzen an.',dict(module=n,kosten=p,nutzen=v))
for filename,obj in [('prompts',questions),('key',keys)]:
    data=json.dumps(obj,ensure_ascii=False,indent=2).encode()
    print(filename,len(obj),hashlib.sha256(data).hexdigest())
    (out/(filename+'.json')).write_bytes(data)
print(keys)