import sys,glob,collections
# Real-picture runs (reviewer point 3): ours from real_c.sh jobs, nvJPEG hardware from real_hw*.sh jobs.
# usage: python3 py/real_summary.py data/h100 div2k=453051 div2k=453052
D=sys.argv[1]
sets={'kodak':['452953'],'div2k':['452954'],'clic':['452955']}
hw={'kodak':['452967','453039'],'div2k':['452968'],'clic':['452969','453040']}
for extra in sys.argv[2:]:
    k,j=extra.split('='); hw[k].append(j)
def rd(jobs):
    r={}
    for j in jobs:
        try: L=open(f'{D}/hjpg_{j}.log').read().splitlines()
        except: continue
        for l in L:
            f=l.split(',')
            if f[0]=='best':
                key=(f[1],int(f[2]),int(f[3]),int(f[4]),int(f[5])); ms=float(f[7])
                r[key]=min(ms,r.get(key,1e9))
            if f[0]=='bench' and f[1]=='hardware':
                key=('hardware',int(f[2]),int(f[3]),int(f[4]),int(f[5])); ms=float(f[7])
                r[key]=min(ms,r.get(key,1e9))
    return r
for s in sets:
    r=rd(sets[s]); r.update({k:v for k,v in rd(hw[s]).items() if k[0]=='hardware'})
    print('==',s)
    print('%-10s %3s %3s | %7s %7s %5s | %7s %7s %7s %5s %5s'%('size','b','q','enc','nvjpeg','x','e2e','gpu','hw','x_e2e','x_gpu'))
    sizes=sorted({(k[1],k[2]) for k in r})
    for w,h in sizes:
        for b in (1,64):
            for q in (75,95):
                g=lambda op: r.get((op,w,h,b,q))
                e,n,E,G,H=g('unfused'),g('nvjpeg'),g('hjpg_e2e'),g('hjpg'),g('hardware')
                f=lambda v:'%7.3f'%v if v else '      -'
                x=lambda a,c:'%5.2f'%(a/c) if a and c else '    -'
                print('%-10s %3d %3d | %s %s %s | %s %s %s %s %s'%(f'{w}x{h}',b,q,f(e),f(n),x(n,e),f(E),f(G),f(H),x(H,E),x(H,G)))
