// 2-D Barnes-Hut t-SNE. No CPU-specific fused contractions or parallel reductions.
// Private ABI with the validated scikit-learn 1.9.1 quadtree on Windows x64.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <vector>

namespace {
struct Cell {
    int64_t parent, child[8], id, point;
    int32_t leaf;
    float width2;
    int64_t depth, count;
    float center[3], mean[3], lo[3], hi[3];
};
static_assert(sizeof(Cell)==160);
struct Point {float x,y;};
struct Block {
    std::vector<double> terms;
};
constexpr int chunk=128;
constexpr int batch=4096;  // independent of worker count; limits temporary storage
struct Engine {
    int workers;
    std::vector<std::thread> pool;
    std::mutex mutex;
    std::condition_variable wake,finished;
    int generation=0, pending=0;
    bool stop=false;
    std::atomic<int> next;
    std::atomic<bool> failed{false};
    std::vector<Point> neg,pos;
    Block blocks[batch/chunk];
    int begin,end;
    const Cell *tree;
    const Point *xy;
    const int64_t *ptr,*index;
    const float *p;
    float theta2;
    explicit Engine(int threads):workers(threads) {
        try {
            for(int i=1;i<workers;++i)pool.emplace_back([this]{run();});
        } catch(...){shutdown(); throw;}
    }
    void shutdown() {
        {std::lock_guard<std::mutex> lock(mutex); stop=true;}
        wake.notify_all();
        for(auto &t:pool)t.join();
    }
    ~Engine(){shutdown();}
    void run(){
        int seen=0;
        for(;;){
            std::unique_lock<std::mutex> lock(mutex);
            wake.wait(lock,[&]{return stop||generation!=seen;});
            if(stop)return;
            seen=generation;
            lock.unlock();
            work();
            lock.lock();
            if(!--pending)finished.notify_one();
        }
    }
    void walk(int64_t node, const Point& ref, Point& f, std::vector<double>& terms) const {
        const auto& c=tree[node];
        const float dx=ref.x-c.mean[0], dy=ref.y-c.mean[1];
        const float r=dx*dx+dy*dy;
        if(c.leaf && std::abs(dx)<=1.e-6f && std::abs(dy)<=1.e-6f)return;
        if(c.leaf || (r>0 && c.width2/r<theta2)){
            const double q=1.f/(1.f+r);
            const double s=static_cast<float>(c.count)*q;
            terms.push_back(s);
            const float m=static_cast<float>(s*q);
            f.x+=m*dx; f.y+=m*dy;
            return;
        }
        for(int j=0;j<4;++j)if(c.child[j]>=0)walk(c.child[j],ref,f,terms);
    }
    void work() noexcept {
        try {
            for(;;) {
                int a=next.fetch_add(chunk,std::memory_order_relaxed);
                if(a>=end)return;
                auto& terms=blocks[(a-begin)/chunk].terms;
                terms.clear();
                for(int i=a;i<std::min(a+chunk,end);++i){
                    const Point u=xy[i];
                    Point f{0,0}, g{0,0};
                    walk(0,u,f,terms);
                    for(int64_t j=ptr[i];j<ptr[i+1];++j) {
                        Point v=xy[index[j]];
                        const float dx=u.x-v.x,dy=u.y-v.y;
                        const float r=dx*dx+dy*dy;
                        const float w=p[j]*(1.f/(1.f+r));
                        g.x+=w*dx; g.y+=w*dy;
                    }
                    neg[i]=f;pos[i]=g;
                }
            }
        } catch(...){failed=true;}
    }
    int gradient(int n,Point* gradient, float* error) {
        neg.resize(n);pos.resize(n);
        double sum=0;
        for(begin=0;begin<n;begin+=batch){
            end=std::min(n,begin+batch);
            next.store(begin,std::memory_order_relaxed);
            {std::lock_guard<std::mutex> lock(mutex); pending=workers-1;++generation;}
            wake.notify_all();
            work();
            {std::unique_lock<std::mutex> lock(mutex);finished.wait(lock,[&]{return !pending;});}
            if(failed)return 2;
            // Preserve the serial traversal order down to every summand.
            for(int j=0;j*chunk<end-begin;++j)
                for(const double s:blocks[j].terms)sum+=s;
        }
        sum=std::max(sum,std::numeric_limits<double>::epsilon());
        float loss=0;
        constexpr float tiny=std::numeric_limits<float>::min();
        for(int i=0;i<n;++i){
            gradient[i]={static_cast<float>(pos[i].x-neg[i].x/sum),
                         static_cast<float>(pos[i].y-neg[i].y/sum)};
            // Scalar, row-major stopping criterion, only every 50 iterations.
            if(error)for(int64_t j=ptr[i];j<ptr[i+1];++j){
                const Point u=xy[i],v=xy[index[j]];
                const float x=u.x-v.x,y=u.y-v.y;
                const float q=static_cast<float>((1.f/(1.f+(x*x+y*y)))/sum);
                const float ratio=std::max(tiny,p[j])/std::max(tiny,q);
                loss=static_cast<float>(loss+static_cast<double>(p[j])*std::log(static_cast<double>(ratio)));
            }
        }
        if(error)*error=loss;
        return 0;
    }
};
}
#define API extern "C" __declspec(dllexport)
API Engine* sm_create(int threads) noexcept {
    if(threads<1||threads>64)return nullptr;
    try{return new Engine(threads);}catch(...){return nullptr;}
}
API void sm_destroy(Engine* engine) noexcept {delete engine;}
API int sm_bh(Engine* e,int n,const Point* xy,const Cell* tree,int nc,const int64_t* ptr,
              const int64_t* index,const float* p,Point* grad,float theta,float* loss) noexcept {
    if(!e||n<=0||!nc||!xy||!tree||!ptr||!index||!p||!grad)return 1;
    for(int k=0;k<nc;++k) {
        if(tree[k].depth>256)return 1;
        for(int j=0;j<4;++j){
            const auto c=tree[k].child[j];
            if(c!=-1 && (c<=k||c>=nc))return 1;
        }
    }
    e->tree=tree;e->xy=xy;e->ptr=ptr;e->index=index;e->p=p;e->theta2=theta*theta;
    try{return e->gradient(n,grad,loss);}catch(...){return 2;}
}
