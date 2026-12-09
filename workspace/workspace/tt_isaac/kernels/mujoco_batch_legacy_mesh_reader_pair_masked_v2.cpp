// Direct native FP32 geometry -> original C single-contact GJK/EPA -> FP32 solver arrays.
#pragma GCC optimize ("Os", "fp-contract=off")
#include "api/dataflow/dataflow_api.h"
#include "mujoco_nativeccd_device_api.cpp"

void kernel_main() {
    const unsigned batch=get_arg_val<uint32_t>(12);
    constexpr auto a0=TensorAccessorArgs<0>();
    constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
    constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
    constexpr auto a6=TensorAccessorArgs<a5.next_compile_time_args_offset()>();
    const auto position=TensorAccessor(a0,get_arg_val<uint32_t>(0));
    const auto rotation=TensorAccessor(a1,get_arg_val<uint32_t>(1));
    const auto metadata=TensorAccessor(a2,get_arg_val<uint32_t>(2));
    const auto distances=TensorAccessor(a3,get_arg_val<uint32_t>(3));
    const auto points=TensorAccessor(a4,get_arg_val<uint32_t>(4));
    const auto frames=TensorAccessor(a5,get_arg_val<uint32_t>(5));
    const auto counts=TensorAccessor(a6,get_arg_val<uint32_t>(6));
 constexpr auto pair_accessor=TensorAccessorArgs<a6.next_compile_time_args_offset()>();
 const auto pair_flags=TensorAccessor(pair_accessor,get_arg_val<uint32_t>(7));
 const unsigned pair_start=get_arg_val<uint32_t>(13);
 const unsigned canonical_slots=get_arg_val<uint32_t>(14);
 const unsigned width_d=get_arg_val<uint32_t>(15);
 const unsigned width_p=get_arg_val<uint32_t>(16);
 const unsigned width_f=get_arg_val<uint32_t>(17);
 const unsigned width_c=get_arg_val<uint32_t>(18);

    const uint32_t first=get_arg_val<uint32_t>(8),stride=get_arg_val<uint32_t>(9),pairs=get_arg_val<uint32_t>(10),slots=get_arg_val<uint32_t>(11);
    static_assert(sizeof(native_ccd::Workspace)<=122880);
    cb_reserve_back(0,64);const uint32_t base=get_write_ptr(0);
 cb_reserve_back(31,1);const unsigned flags_base=get_write_ptr(31);unsigned cached_tag=0xffffffffu;

    void* workspace=reinterpret_cast<void*>(base);
    auto* input=reinterpret_cast<double*>(base+122880);
    auto* packed=reinterpret_cast<uint32_t*>(base+131072);
    auto* contact=reinterpret_cast<double*>(base+196608);
    auto* stats=reinterpret_cast<double*>(base+196736);
    auto* dist=reinterpret_cast<volatile float*>(base+197120);
    auto* pos=reinterpret_cast<volatile float*>(base+197152);
    auto* frame=reinterpret_cast<volatile float*>(base+197216);
    auto* count=reinterpret_cast<volatile uint32_t*>(base+197376);
    for(uint32_t task=first;task<pairs*batch;task+=stride) {
        const uint32_t pair=task%pairs,env=task/pairs;
 const unsigned global_pair=pair_start+pair,tag=env*320+global_pair/8;
 if(tag!=cached_tag){noc_async_read(get_noc_addr(tag/32,pair_flags)+(tag%32)*32,flags_base+(tag%2)*32,32);noc_async_read_barrier();cached_tag=tag;}
 if(!reinterpret_cast<const volatile uint32_t*>(flags_base+(tag%2)*32)[global_pair%8]){
  for(unsigned i=0;i<width_d;i++)dist[i]=1.f;
  for(unsigned i=0;i<width_p;i++)pos[i]=0.f;
  for(unsigned i=0;i<width_f;i++)frame[i]=0.f;
  for(unsigned slot=0;slot<canonical_slots;slot++)for(unsigned i=0;i<9;i++)frame[slot*9+i]=(i%4==0)?1.f:0.f;
  for(unsigned i=0;i<width_c;i++)count[i]=0;
  noc_async_write_page(task,distances,reinterpret_cast<uint32_t>(dist));noc_async_write_page(task,points,reinterpret_cast<uint32_t>(pos));
  noc_async_write_page(task,frames,reinterpret_cast<uint32_t>(frame));noc_async_write_page(task,counts,reinterpret_cast<uint32_t>(count));noc_async_write_barrier();
  continue;
 }

        for(uint32_t j=0;j<4;j++)noc_async_read_page(pair*4+j,metadata,base+131072+j*8192);
        noc_async_read_barrier();
        const auto* constants=reinterpret_cast<const double*>(packed+8176);
        for(uint32_t body=0;body<2;body++) {
            uint32_t geom=packed[body],offset=body*15;
            noc_async_read_page(env*118+geom,position,base+123392);
            for(uint32_t row=0;row<3;row++)noc_async_read_page(env*354+geom*3+row,rotation,base+123520+row*128);
            noc_async_read_barrier();
            const auto* x=reinterpret_cast<volatile float*>(base+123392);
            for(uint32_t j=0;j<3;j++)input[offset+j]=static_cast<double>(x[j]);
            for(uint32_t row=0;row<3;row++) {
                const auto* r=reinterpret_cast<volatile float*>(base+123520+row*128);
                for(uint32_t col=0;col<3;col++)input[offset+3+row*3+col]=static_cast<double>(r[col]);
            }
            for(uint32_t j=0;j<3;j++)input[offset+12+j]=constants[body*3+j];
        }
        input[30]=constants[6];input[31]=constants[7];
        int* descriptor=reinterpret_cast<int*>(packed+2);
        const float* vertices=reinterpret_cast<float*>(packed+16);
        const int* graphs=reinterpret_cast<int*>(packed+16+3*(descriptor[2]+descriptor[3]));
        int n=nativeccd_contacts(input,descriptor,vertices,graphs,contact,stats,workspace);
        for(uint32_t j=0;j<8;j++)dist[j]=1.f;
        for(uint32_t j=0;j<16;j++)pos[j]=0.f;
        for(uint32_t j=0;j<40;j++)frame[j]=0.f;
        for(uint32_t j=0;j<slots;j++)for(uint32_t k=0;k<9;k++)frame[j*9+k]=(k%4==0)?1.f:0.f;
        for(uint32_t j=0;j<8;j++)count[j]=0;
        count[0]=n;count[1]=static_cast<uint32_t>(stats[3]);count[2]=sizeof(native_ccd::Workspace);
        count[3]=static_cast<uint32_t>(stats[0]);count[4]=static_cast<uint32_t>(stats[1]);count[5]=static_cast<uint32_t>(stats[2]);count[6]=static_cast<uint32_t>(stats[4]);
        if(n==1) {
            dist[0]=static_cast<float>(contact[0]);
            for(uint32_t j=0;j<3;j++)pos[j]=static_cast<float>(contact[1+j]);
            for(uint32_t j=0;j<9;j++)frame[j]=static_cast<float>(contact[4+j]);
        }
        noc_async_write_page(task,distances,base+197120);
        noc_async_write_page(task,points,base+197152);
        noc_async_write_page(task,frames,base+197216);
        noc_async_write_page(task,counts,base+197376);
        noc_async_write_barrier();
    }
 cb_push_back(31,1);cb_pop_front(31,1);
}
