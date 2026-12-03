/* Worm Monte Carlo for equal-weight dimer coverings of the honeycomb (brick) lattice, LxL periodic.
   The worm's tail (A site) and head (B site) are a monomer pair; their separation histogram gives G(r). */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
static uint64_t s[2]={0x12345678abcdefULL,0x9876543210fedcbULL};
static inline uint64_t rng(void){uint64_t s1=s[0];const uint64_t s0=s[1];s[0]=s0;s1^=s1<<23;s[1]=s1^s0^(s1>>17)^(s0>>26);return s[1]+s0;}
int L,N; int *mate;
static inline int idx(int x,int y){x=(x%L+L)%L;y=(y%L+L)%L;return x*L+y;}
static inline void nbrs(int v,int *nb){int x=v/L,y=v%L;nb[0]=idx(x+1,y);nb[1]=idx(x-1,y);nb[2]=((x+y)%2==0)?idx(x,y+1):idx(x,y-1);}
int main(int argc,char**argv){
  L=atoi(argv[1]); long nworms=atol(argv[2]); N=L*L; mate=malloc(N*sizeof(int));
  for(int x=0;x<L;x++)for(int y=0;y<L;y++){int v=idx(x,y); if((x+y)%2==0) {mate[v]=idx(x,y+1); mate[idx(x,y+1)]=v;}}
  int R=L/2; double *hist=calloc(R*R*4+1,sizeof(double)); long *cnt=calloc(R+1,sizeof(long));
  double *G=calloc(R+1,sizeof(double)); long steps=0;
  for(long w=0;w<nworms;w++){
    int a0; do{a0=rng()%N;}while(((a0/L)+(a0%L))%2!=0);       /* tail: an A site */
    int b=mate[a0]; mate[a0]=-1; mate[b]=-1;                   /* head: its partner, now unmatched */
    while(1){
      if(w>nworms/10){ int dx=(b/L)-(a0/L), dy=(b%L)-(a0%L); if(dx>L/2)dx-=L; if(dx<-L/2)dx+=L; if(dy>L/2)dy-=L; if(dy<-L/2)dy+=L;
        double X=dx*sqrt(3.0)/2.0, Y=dy*1.5; int r=(int)floor(sqrt(X*X+Y*Y)+0.5); if(r<=R) G[r]+=1; steps++; }
      int nb[3]; nbrs(b,nb); int a=nb[rng()%3];
      if(a==a0){ mate[a0]=b; mate[b]=a0; break; }              /* worm closes */
      int b2=mate[a]; mate[a]=b; mate[b]=a; mate[b2]=-1; b=b2;  /* head moves */
    }
  }
  /* number of B sites at each rounded distance from an A site (for normalization) */
  for(int x=0;x<L;x++)for(int y=0;y<L;y++){ if((x+y)%2==0) continue; int dx=x, dy=y; if(dx>L/2)dx-=L; if(dy>L/2)dy-=L; double X=dx*sqrt(3.0)/2.0,Y=dy*1.5; int r=(int)floor(sqrt(X*X+Y*Y)+0.5); if(r<=R) cnt[r]++; }
  for(int r=1;r<=R;r++) if(cnt[r]>0) printf("%d %.6e\n", r, G[r]/cnt[r]/steps);
  return 0;
}
