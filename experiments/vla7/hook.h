#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
static void send_tensor(int fd,const struct ggml_tensor *t){
    GGML_ASSERT(t->ne[2]==1 && t->ne[3]==1);
    float *row=malloc(sizeof(float)*t->ne[0]);
    for(int j=0;j<t->ne[1];j++){
        char *p=(char*)t->data+j*t->nb[1];
        if(t->type==GGML_TYPE_F32)memcpy(row,p,4*t->ne[0]);
        else if(t->type==GGML_TYPE_BF16)ggml_bf16_to_fp32_row((const ggml_bf16_t*)p,row,t->ne[0]);
        else if(t->type==GGML_TYPE_F16)ggml_fp16_to_fp32_row((const ggml_fp16_t*)p,row,t->ne[0]);
        else GGML_ABORT("unsupported probe tensor type");
        size_t pos=0,total=4*t->ne[0];while(pos<total){ssize_t n=write(fd,(char*)row+pos,total-pos);GGML_ASSERT(n>0);pos+=n;}
    }
    free(row);
}
static void execute_projection(const struct ggml_tensor *w,const struct ggml_tensor *x,struct ggml_tensor *dst,const char *path){
    struct sockaddr_un addr={.sun_family=AF_UNIX};GGML_ASSERT(strlen(path)<sizeof(addr.sun_path));strcpy(addr.sun_path,path);
    int fd=socket(AF_UNIX,SOCK_STREAM,0);GGML_ASSERT(fd>=0 && connect(fd,(struct sockaddr*)&addr,sizeof(addr))==0);
    int64_t sizes[3]={w->ne[0],w->ne[1],x->ne[1]};GGML_ASSERT(write(fd,sizes,sizeof(sizes))==sizeof(sizes));
    send_tensor(fd,w);send_tensor(fd,x);
    GGML_ASSERT(dst->type==GGML_TYPE_F32 && ggml_is_contiguous(dst));
    size_t pos=0,total=ggml_nbytes(dst);while(pos<total){ssize_t n=read(fd,(char*)dst->data+pos,total-pos);GGML_ASSERT(n>0);pos+=n;}
    close(fd);
}
