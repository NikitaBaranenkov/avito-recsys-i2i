#include <cstdint>
#include <algorithm>
#include <vector>
#include <cmath>
#include <unordered_map>
using namespace std;
struct Event {int i,u,t,e;};
struct Edge {int u; bool seen=false; vector<int> src[2],dst[3];};
constexpr int D=86400;
bool transition(const vector<int>&a,const vector<int>&b){
 for(int t:a)for(int s:b)if(t<s&&s<=t+D)return true;
 return false;
}
extern "C" void edges(int T,int n,Event* events,int rows,int *queries,float*out){
 unordered_map<int,vector<Edge>> index;
 for(int j=0;j<n;j++){
  auto [i,u,t,e]=events[j];
  auto &v=index[i];
  if(v.empty()||v.back().u!=u)v.push_back({u});
  auto &r=v.back();
  if(!e&&t>=T-7*D)r.seen=true;
  if(e<2&&t<T-D)r.src[e].push_back(t);
  if(e)r.dst[e].push_back(t);
 }
 for(int j=0;j<rows;j++,queries+=8,out+=12){
  int u=queries[0],i=queries[1];
  auto &b=index[i];int di=0;
  for(auto &r:b)di+=r.u!=u&&r.seen;
  for(int k=0;k<6;k++){
   int a=queries[2+k];if(a==i||a==INT32_MIN)continue;
   auto &v=index[a];int da=0,s=0,c=0,g=0,f=0,l=0;size_t z=0;
   for(auto &r:v){
    if(r.u==u)continue;
    da+=r.seen;s+=!r.src[0].empty();
    while(z<b.size()&&b[z].u<r.u)z++;
    if(z==b.size()||b[z].u!=r.u)continue;
    auto &h=b[z];c+=r.seen&&h.seen;
    g+=transition(r.src[0],h.dst[2]);
    if(!k){f+=transition(r.src[1],h.dst[2]);l+=transition(r.src[0],h.dst[1]);}
   }
   out[k]=da&&di?c/sqrt(double(da)*di):NAN;
   out[6+k]=s?float(g)/s:NAN;
   if(!k){out[12]=c;out[13]=da;out[14]=di;out[15]=g;out[16]=s;out[17]=f;out[18]=l;}
  }
  out+=7;
 }
}
