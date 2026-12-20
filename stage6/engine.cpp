#include <algorithm>
#include <cmath>
#include <array>
#include <vector>
#include <unordered_map>
#include <unordered_set>
using namespace std;
struct Item{int id,loc,end,v1,v7;};
struct Ev{int u,i,t,e;};
struct Stat{int week=0,prev=0,last=0,views=0,people=0,msg=0;bool first=true;};
using Pair=pair<double,int>;
constexpr int day=86400;
struct Index{
 Item*a;Ev*b;int n,z,T; double*c;long long*counts;
 vector<vector<int>> inv;
 vector<Stat> st;
 vector<int> left,right,act;
 vector<int> trend;
 Index(Item*A,int N,Ev*B,int Z,int t,double*C,long long*cnt):a(A),b(B),n(N),z(Z),T(t),c(C),counts(cnt),inv(N),st(N),left(Z),right(Z),act(Z){
  for(int l=0,r;l<z;l=r){
   int start=l;
   for(r=l;r<z&&b[r].u==b[l].u;r++){
    auto x=b[r];int age=T-x.t;
    if(r>l&&(b[r-1].t-x.t>c[12]*60||r-start>=int(c[8])*2)){
     fill(left.begin()+start,left.begin()+r,start);fill(right.begin()+start,right.begin()+r,r);
     counts[3]++;start=r;
    }
    auto&s=st[x.i];
    if(x.e!=2)inv[x.i].push_back(r);
    if(x.e==2)s.msg+=age<7*day;
    if(x.e)continue;
    s.views+=age<=c[15]*3600;
    if(s.first||s.last!=x.u){
     s.first=false;s.last=x.u;s.people++;s.week+=age<=7*day;s.prev+=age<=c[15]*3600;counts[2]++;
    }
   }
   fill(left.begin()+start,left.begin()+r,start);fill(right.begin()+start,right.begin()+r,r);
   fill(act.begin()+l,act.begin()+r,r-l);
   counts[3]++;counts[0]++;counts[1]+=r-l>2*c[8]+1;
  }
  if(int(c[0])==5){
   for(int i=0;i<n;i++)trend.push_back(i);
   stable_sort(trend.begin(),trend.end(),[&](int i,int j){return value(i)>value(j);});
  }
 }
 double value(int i){
  auto s=st[i];return (s.prev+.2*s.views+0.01)/sqrt(5.+s.week)*pow((1.+s.msg)/(30.+s.week),c[16]);
 }
 void run(int u,int*s,int ns,int*ban,int nb,int*f,int nf,int K,int*out,double*score){
  int mode=c[0],cap=c[8],cut=T-day*c[2],W=T-day*c[1];
  unordered_set<int> bad(ban,ban+nb);
  if(c[17])bad.insert(f,f+nf);
  auto ok=[&](int i){return a[i].end>=W&&!bad.count(i);};
  unordered_map<int,array<double,3>> acc;
  vector<Pair> rank;
  auto add=[&](int i,double v){
   if(!(v>0))return;
   auto&x=acc[i];
   if(c[5]==0)x[0]+=v;
   else if(c[5]==1)x[0]=max(x[0],v);
   else for(auto&y:x)if(v>y)swap(y,v);
  };
  if(mode==5){
   int m=0;
   for(int i:trend)if(ok(i)){
    bool same=a[i].loc!=-1&&a[i].loc==a[s[0]].loc;
    add(i,value(i)*(same?1+c[18]:1));
    if(!c[18]&&++m>=K)break;
   }
  }else if(mode==4){
   unordered_map<int,double> sessions;
   for(int p=0;p<ns;p++){
    int id=s[p],prev=-1;
    for(int j:inv[id]){
     int l=left[j];
     if(l==prev||b[j].t<cut||(c[9]&&b[j].u==u))continue;
     prev=l;
     sessions[l]+=(s[p+ns]?c[10]:1.)/(1+p*.35)*pow(log(2.+z/(1.+inv[id].size())),c[6]);
    }
   }
   vector<Pair> near;
   for(auto [l,v]:sessions)near.emplace_back(-v*exp((b[l].t-T)/(day*c[3]))/sqrt(3.+right[l]-l),l);
   int take=min(int(near.size()),int(c[13]));
   partial_sort(near.begin(),near.begin()+take,near.end());
   for(int p=0;p<take&&p<c[14];p++){
    auto [neg,l]=near[p];unordered_set<int> got;
    for(int h=l;h<right[l];h++){
     auto y=b[h];if(y.t<cut||y.e==2||!ok(y.i)||!got.insert(y.i).second)continue;
     add(y.i,-neg*(y.e==1?c[10]:1.)*exp((y.t-b[l].t)*c[19]/3600.));counts[4]++;
    }
   }
  }else for(int p=0;p<ns;p++){
   int id=s[p];double decay=(s[p+ns]?c[10]:1.)/(1+p*c[4]);
   if(c[20]>0)decay*=exp(-s[2*ns+p]/(day*c[20]));
   unordered_map<int,array<double,3>> edges;int prior=0;bool init=false;
   for(int j:inv[id]){
    auto x=b[j];if(x.t<cut||(c[9]&&x.u==u)||(x.e&&mode!=6&&c[21]==0))continue;
    if((mode==3||c[21]==1)&&init&&x.u==prior)continue;
    prior=x.u;init=true;
    unordered_set<int> seen;
    for(int h=max(0,j-cap);h<min(z,j+cap+1);h++){
     auto y=b[h];if(y.u!=x.u||y.i==id||y.t<cut)continue;
     if(mode==6){if(y.e!=2||x.t<=y.t||x.t-y.t>3600*c[15])continue;}
     else if(y.e==2||(y.e&&c[21]==0))continue;
     if((mode==3||c[21]==1)&&!seen.insert(y.i).second)continue;
     double weight=1/sqrt(1.+act[j]/20.);
     if(mode==3)weight=pow(1./((1.+st[id].people)*act[j]),c[6]);
     double temporal=c[3]>0?exp((min(x.t,y.t)-T)/(day*c[3])):1.;
     if(x.e==1||y.e==1)weight*=c[10];
     auto&e=edges[y.i];e[0]+=weight*temporal;e[1]++;counts[4]++;
    }
   }
   counts[5]+=edges.size();
   vector<Pair> neighbors;
   for(auto&entry:edges){
    int i=entry.first;auto e=entry.second;
    if(!ok(i))continue;
    double a1=10.+st[id].week+inv[id].size(),a2=10.+st[i].week+inv[i].size();
    double val=c[21]==2?log1p(e[0]):e[0];
    if(mode==3)val/=pow(1.+st[i].people,c[7]);
    else if(c[22]==1)val*=log(2.+counts[0]/(1.+st[i].people));
    else if(c[22]==2)val=(c[23]+1)*val/(val+c[23]*(1-c[24]+c[24]*a2/(10.+double(z)/n)));
    else val*=c[6]==.5?1/sqrt(a1*a2):1/(pow(a1,c[6])*pow(a2,1-c[6]));
    val*=e[1]/(e[1]+c[11]);
    if(c[13]>0)neighbors.emplace_back(-val,i);else if(c[5]==0){if(val>0)acc[i][0]+=val*decay;}else add(i,val*decay);
   }
   if(c[13]>0){
    int take=min(int(neighbors.size()),int(c[13]));
    partial_sort(neighbors.begin(),neighbors.begin()+take,neighbors.end());
    for(int l=0;l<take;l++)add(neighbors[l].second,-neighbors[l].first*decay);
   }
  }
  for(auto &[i,x]:acc)rank.emplace_back(-x[0]-x[1]-x[2],i);
  int take=min(K,(int)rank.size());partial_sort(rank.begin(),rank.begin()+take,rank.end());
  for(int l=0;l<take;l++){out[l]=rank[l].second;score[l]=-rank[l].first;}
 }
};
extern "C" Index* build(Item*a,int n,Ev*b,int z,int t,double*c,long long*cnt){return new Index(a,n,b,z,t,c,cnt);}
extern "C" void search(Index*m,int u,int*s,int ns,int*b,int nb,int*f,int nf,int K,int*out,double*score){m->run(u,s,ns,b,nb,f,nf,K,out,score);}
extern "C" void release(Index*m){delete m;}
