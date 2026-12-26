"""PyPI facts for the 15,000 most downloaded packages, kept small."""
import json, sys, urllib.request, concurrent.futures as cf, time, pathlib
UA={"User-Agent":"python-urllib research-packages-list"}
def get(u,t=40):
    for i in range(3):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=t))
        except urllib.error.HTTPError as e:
            if e.code==404: return None
            time.sleep(2+i*3)
        except Exception: time.sleep(1+i)
    return "err"
top=get("https://hugovk.github.io/top-pypi-packages/top-pypi-packages.min.json")
print(top["last_update"],len(top["rows"]),file=sys.stderr)
def one(r):
    d=get(f"https://pypi.org/pypi/{r['project']}/json")
    if d in (None,"err"): return {"name":r["project"],"downloads":r["download_count"],"error":d or "404"}
    i=d["info"]
    rel=[]
    for v,fs in d["releases"].items():
        if fs: rel.append([v,min(f["upload_time"] for f in fs)[:10],all(f["yanked"] for f in fs),any(f["packagetype"]=="bdist_wheel" for f in fs)])
    return {"name":i["name"],"downloads":r["download_count"],"classifiers":i["classifiers"],"requires":i["requires_dist"] or [],"urls":{**(i["project_urls"] or {}),"home":i["home_page"]},"summary":i["summary"],"releases":rel}
s=time.time()
with cf.ThreadPoolExecutor(48) as ex: rows=list(ex.map(one,top["rows"]))
json.dump({"list_date":top["last_update"],"rows":rows},open("pypi.json","w"))
print(len(rows),sum("error" in r for r in rows),round(time.time()-s),"s",file=sys.stderr)
