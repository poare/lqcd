from fractions import Fraction as F
g=F(".1051");r=F(".08125");w=F("1.155");L=F(".312")
D=F(".00148");dl=F(".00134")
hi=F(".1121");lo=F(".1075")
e=F(".00015242");emin=F(".00015240")
tau=F("1e-8")
X=F(".120");Y=F(".00094");G=F(".030");b=F(".389")
def err(t):return tau*(1+352*t)
def rho(t,d):return Y*t+err(t)+d*(L+w*X*t)
def floor(d):return emin-tau-d*hi-d*d/6-(tau+d*L)**2/(g-w*d)
def margin(d):
    perturb=d*hi+d*d*(1+X)**2/6+d*(2*b*G+G*G)+err(1)*(1+X)
    return F(".000575")-e-F(".000022")-F(".000007")-perturb-rho(1,d)**2/(g-r-w*d)
def parabola(t,d,c):
    v=e+F(".000022")*t-F(".000568")*t*t-d*lo
    v+=d*d*(1+X*t)**2/6+d*(2*b*G*t+G**2*t*t)
    return v+err(t)*(1+X*t)+rho(t,d)**2/(g-r*c-w*d)
def upper(l,h,d):
    c=parabola(0,d,h)
    a=(parabola(1,d,h)+parabola(-1,d,h))/2-c
    b=parabola(1,d,h)-a-c
    assert a<0
    x=max(l,min(h,-b/(2*a)))
    return x,parabola(x,d,h)
def run():
    spread=2*F(".028")*F(".388")
    diff=2*F(".00101")*F(".389")+F(".028")**2/4
    assert F(".111")+diff<hi
    assert (lo+diff)**2<(F(".104")**2+F(".114")**2)/2-spread**2/4
    assert floor(dl)>0 and margin(D)>0
    assert w*w>=F(4,3)
    assert floor(F(".00098"))-F(".00098")*(b*b-hi)>0
    assert F(".00098")*b*b<D*hi
    print(float(floor(dl)),float(margin(D)))
    for d in [D,dl]:
        for l,h in [(0,F(".25")),(F(".25"),F(".5")),(F(".5"),1)]:
            x,y=upper(l,h,d)
            if d==D or l>=F(".5"):assert y<0
            print(float(d),float(x),float(y))
    A=X/2+rho(1,D)/(g-r/2-w*D)
    assert -lo+2*L*A+w*A*A+D*(1+A)**2/3<0
    print(float(A),float(-lo+2*L*A+w*A*A+D*(1+A)**2/3))
if __name__=='__main__':run()
