#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" int suppress(const float* b,const int64_t* group,int n,float w,float threshold,int limit,int64_t* keep) {
    int count=0;
    for(int i=0;i<n && count<limit;i++){
        const float* a=b+4*i;
        bool accept=true;
        for(int j=0;j<count && accept;j++){
            int k=keep[j];
            if(group[k]!=group[i])continue;
            const float* d=b+4*k;
            float h=std::min(a[3],d[3])-std::max(a[1],d[1]);
            if(h<=0)continue;
            float overlap=0;
            for(int t=-1;t<=1;t++)
                overlap+=std::max(0.f,std::min(a[2],d[2]+t*w)-std::max(a[0],d[0]+t*w));
            float inter=h*overlap;
            float area=(a[2]-a[0])*(a[3]-a[1])+(d[2]-d[0])*(d[3]-d[1]);
            accept = inter <= threshold*(area-inter);
        }
        if(accept)keep[count++]=i;
    }
    return count;
}
