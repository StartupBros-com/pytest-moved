"""Who does the work: people who wrote 80% of the last year of commits in each trial package. Run from the folder above."""
import subprocess,sys,collections
sys.path.insert(0, ".")
from trial import PACKAGES
few=0
for p in PACKAGES:
    r=subprocess.run(['gh','api','--paginate',f'repos/{p[2]}/commits?since=2025-12-24T00:00:00Z&per_page=100','--jq','.[]|(.author.login // .commit.author.name)+"|"+(.author.type // "User")+"|"+((.parents|length)|tostring)'],capture_output=True,text=True).stdout.split('\n')
    c=collections.Counter(l.split('|')[0] for l in r if l and '|User|' in l and 'bot' not in l.lower() and l.endswith('|1'))
    n=sum(c.values()); s=0; k=0
    for _,x in c.most_common():
        if s>=0.8*n: break
        s+=x; k+=1
    few+=k<=3; print(p[0],'commits',n,'people',len(c),'who made 80%',k)
print('3 or fewer people make 80%:',few,'of',len(PACKAGES))
