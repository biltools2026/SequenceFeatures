/* 程序运行流程：读参数 → 读数据 → 设置 cat/classwt → checkin
→ (可选) roughfix/xfill 缺失值
→ 外层 nmd 循环（变量选择迭代）
  → 中层 nmf 循环（缺失值迭代填充）
    → makea 预处理
    → 内层 jb 循环（每棵树）
      → bootstrap 抽样
      → moda 准备数据
      → buildtree 建树
      → xtranslate 转换分割点
      → (可选) getweights
      → testreebag 袋外预测
      → (可选) preprox
      → testreelite 测试集预测
      → 输出进度
      → (可选) varimp 变量重要性
      → (可选) 保存森林
    → (若 nmf < nmissfill) comprox + impute
  → (若 imp=1) finishimp + 变量选择
→ 归一化投票
→ (可选) comprox / myscale / impn 输出 / 交互作用 / 快速重要性 / 原型 / 离群点
→ 汇总输出（混淆矩阵）
→ (可选) 读参数或运行已保存森林

nodestatus的三种值：1 = 已分裂，2 = 存在但未分裂，-1 = 叶节点。
最后一步：nodestatus(k) == 2 的节点被改成 -1（这些是队列末尾没来得及分裂的节点）。
ndbigtree 通过从 nrnodes 往下减去 nodestatus == 0 的项得到。
nodeclass 只对叶节点计算。

特征重要性输出的设置:
fortran
    imp = 1
	parameter(
     &		isumout	= 	1,
     &		idataout=	0,
     &		impfastout=	1,
     &		impout=		2,
     &		impnout=	0,
     &		interout=	0,
     &		iprotout=	1,
     &		iproxout=	1,
     &		iscaleout=	0,
     &		ioutlierout=	1)
     
重要性输出结果为save-impfast，每一行是：变量号    avgini(变量) / 平均avgini
这是一个相对 Gini 重要性，值越大说明该变量在树的分裂中贡献越大。
所有变量的平均值应该等于 1.0（因为 avgini(m)/tavg，tavg 是所有变量的平均）。
这个文件是怎么来的，看prog1.f里的代码：
fortran
	if(impfastout.eq.1) then
		tavg=0
		do k=1,mdimt
			m=msm(k)
			tavg=tavg+avgini(m)
		enddo
		tavg=tavg/mdimt
		do k=1,mdimt
			m=msm(k)
			write(8,*) m,avgini(m)/tavg
		enddo
		close(8)
	endif
    avgini(m) 是在每棵树构建后累加的 tgini(m)，tgini(m) 是该树中变量 m 用于分裂时的 Gini 减少量之和。
    tavg 是所有变量 avgini 的平均值。
    输出 avgini(m)/tavg，所以平均值是 1.0。
这个输出不需要置换，计算量小，所以叫 impfastout（fast importance）。

save-impfast和save-importance-data的区别
文件	                   参数	         内容	                       计算量
save-impfast	        impfastout=1	Gini 重要性（相对值）	    小，不需要置换
save-importance-data	impout=1	置换重要性 + z-score + 显著性	大，需要对每个变量置换后重新预测

save-impfast 已经生成，说明 Gini 重要性正常。

impout= 1,   ! 输出到文件 save-importance-data

避免在goto跳过的代码块中定义变量，需要将变量定义移到goto标签之前
随机森林代码主要修改这个文件。randomforestnew文件用于参考使用 */
#include <windows.h>  // Windows API
#include <iostream>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>
#include <map>
#include <cmath>
#include <ctime>
#include <algorithm>
#include <sstream>
#include <limits>
#include <float.h>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <string>
using namespace std;
#define _CRT_SECURE_NO_WARNINGS

using namespace std;

// ============================================================
// 运行期变量（从数据文件确定）
// ============================================================
int mdim;      // 特征数
int ntrain;    // 训练样本数
int nclass;    // 类别数
int ntest;     // 测试样本数

// ============================================================
// 编译期上界（根据你的数据集调整）
// ============================================================
const int MAX_MDIM    = 500;      // 最大特征数
const int MAX_NSAMPLE = 50000;    // 最大训练样本数
const int MAX_NTEST   = 50000;    // 最大测试样本数
const int MAX_NCLASS  = 100;      // 最大类别数
const int MAX_NRNODES = 2 * MAX_NSAMPLE + 1;  // 最大节点数

// 固定参数
const int maxcat = 1;
const int labelts = 1;
const int labeltr = 1;

// SET RUN PARAMETERS
const int mtry0 = 6;
const int ndsize = 1;
const int jbt = 1000;
const int look = 10;
const int lookcls = 1;
const int jclasswt = 0;
const int mdim2nd = 0;
const int mselect = 0;

// SET IMPORTANCE OPTIONS
const int imp = 1;
const int interact = 0;
const int impn = 0;

// SET PROXIMITY COMPUTATIONS
const int nprox = 0;

// SET OPTIONS BASED ON PROXIMITIES
const int noutlier = 0;
const int nscale = 0;
const int nprot = 0;

// REPLACE MISSING VALUES
const float code = -999.0f;
const int missfill = 0;

// GRAPHICS
const int iviz = 0;

// SAVING A FOREST
const int isaverf = 0;     // RFtest中const int isaverf = 0;
const int isavepar = 0;
const int isavefill = 0;
const int isaveprox = 0;

// RUNNING A SAVED FOREST
const int irunrf = 1;      // RFtest测试模型，需要const int irunrf = 1;
const int ireadpar = 0;
const int ireadfill = 0;
const int ireadprox = 0;

// OUTPUT CONTROLS
const int isumout = 1;
const int idataout = 0;
const int impfastout = 0;
const int impout = 0;
const int impnout = 0;
const int interout = 0;
const int iprotout = 1;
const int iproxout = 1;
const int iscaleout = 0;
const int ioutlierout = 1;

// ============================================================
// 运行期派生量
// ============================================================
int nsample;   // = (2 - labeltr) * ntrain
int nrnodes;   // = 2 * nsample + 1
int mimp;      // = imp * (mdim - 1) + 1
int ntest0;    // = ntest
int nearvalue; // = nprox * (nsample - 1) + 1
int nrnn;      // = ntrain (和 Fortran 一致)
unsigned int iseed;

// 这些在 nprox=0、nprot=0、nscale=0、interact=0 时是固定值
const int ifprot = 0;
const int ifscale = 0;
const int iftest = 1;
const int nprot0 = 1;
const int nscale0 = 1;
const int mdim0 = 1;

// ============================================================
// 全局数组（用上界声明）
// ============================================================
// ============================================================
// 全局数组（用上界声明）
// ============================================================
// 注意：MAX_NEAR 在 nprox=0 时取 2（nearvalue=1），
//       如果开 nprox=1，改成 MAX_NSAMPLE+1
const int MAX_NEAR = 2;

float x[MAX_MDIM+1][MAX_NSAMPLE+1];
float xts[MAX_MDIM+1][MAX_NTEST+1];
float v5[MAX_MDIM+1];
float v95[MAX_MDIM+1];
float tgini[MAX_MDIM+1];
float zt[MAX_MDIM+1];
float avgini[MAX_MDIM+1];

float votes[mdim0+1][jbt+1];
float effect[mdim0+1][mdim0+1];
float teffect[mdim0+1][mdim0+1];
float hist[mdim0+1+1][mdim0+1];
float g[mdim0+1];
float fillvals[MAX_MDIM+1];
float rinpop[MAX_NEAR+1][jbt+1];

float dgini[MAX_NRNODES+1];
float xbestsplit[MAX_NRNODES+1];
float tnodewt[MAX_NRNODES+1];
float tw[MAX_NRNODES+1];
float tn[MAX_NRNODES+1];
float v[MAX_NSAMPLE+1];
float win[MAX_NSAMPLE+1];
float temp[MAX_NSAMPLE+1];

float q[MAX_NCLASS+1][MAX_NSAMPLE+1];
float devout[MAX_NCLASS+1];
float classwt[MAX_NCLASS+1];
float wr[MAX_NCLASS+1];
float tmissts[MAX_NCLASS+1];
float tmiss[MAX_NCLASS+1];
float tclasspop[MAX_NCLASS+1];
float wl[MAX_NCLASS+1];
float rmedout[MAX_NCLASS+1];

float tclasscat[MAX_NCLASS+1][maxcat+1];
float qts[MAX_NCLASS+1][MAX_NTEST+1];
float classpop[MAX_NCLASS+1][MAX_NRNODES+1];

float signif[MAX_MDIM+1];
float zscore[MAX_MDIM+1];
float sqsd[MAX_MDIM+1];
float avimp[MAX_MDIM+1];
float qimp[MAX_NSAMPLE+1];
float qimpm[MAX_NSAMPLE+1][MAX_MDIM+1];

float tout[MAX_NEAR+1];
float outtr[MAX_NEAR+1];
float xc[maxcat+1];
float dn[maxcat+1];
float cp[maxcat+1];
float cm[maxcat+1];
float votecat[maxcat+1];
float freq[maxcat+1];
float wc[MAX_NSAMPLE+1];
float outts[MAX_NTEST+1];

float popclass[nprot0+1][MAX_NCLASS+1];

float protlow[MAX_MDIM+1][nprot0+1][MAX_NCLASS+1];
float prot[MAX_MDIM+1][nprot0+1][MAX_NCLASS+1];
float prothigh[MAX_MDIM+1][nprot0+1][MAX_NCLASS+1];

float protfreq[MAX_MDIM+1][nprot0+1][MAX_NCLASS+1][maxcat+1];

float rpop[MAX_NRNODES+1];
float protv[MAX_MDIM+1][nprot0+1][MAX_NCLASS+1];
float wtx[MAX_NSAMPLE+1];
float protvlow[MAX_MDIM+1][nprot0+1][MAX_NCLASS+1];
float protvhigh[MAX_MDIM+1][nprot0+1][MAX_NCLASS+1];

int cat[MAX_MDIM+1];
int iv[MAX_MDIM+1];
int msm[MAX_MDIM+1];
int muse[MAX_MDIM+1];
int irnk[MAX_MDIM+1][jbt+1];
int missing[MAX_MDIM+1][MAX_NEAR+1];
int a[MAX_MDIM+1][MAX_NSAMPLE+1];
int asave[MAX_MDIM+1][MAX_NSAMPLE+1];
int b[MAX_MDIM+1][MAX_NSAMPLE+1];

int cl[MAX_NSAMPLE+1];
int out[MAX_NSAMPLE+1];
int nodextr[MAX_NSAMPLE+1];
int nodexvr[MAX_NSAMPLE+1];
int jin[MAX_NSAMPLE+1];
int joob[MAX_NSAMPLE+1];
int pjoob[MAX_NSAMPLE+1];
int ndbegin[MAX_NEAR+1][jbt+1];
int jvr[MAX_NSAMPLE+1];
int jtr[MAX_NSAMPLE+1];
int jest[MAX_NSAMPLE+1];
int ibest[MAX_NSAMPLE+1];
int isort[MAX_NSAMPLE+1];
int loz[MAX_NEAR+1][MAX_NSAMPLE+1];

int ta[MAX_NSAMPLE+1];
int ncase[MAX_NSAMPLE+1];
int idmove[MAX_NSAMPLE+1];
int kpop[MAX_NRNODES+1];

int jests[MAX_NTEST+1];
int jts[MAX_NTEST+1];
int iwork[MAX_NEAR+1];
int nodexts[MAX_NTEST+1];
int clts[MAX_NTEST+1];
int imax[MAX_NTEST+1];
int jinb[MAX_NEAR+1][jbt+1];

int bestsplitnext[MAX_NRNODES+1];
int bestvar[MAX_NRNODES+1];
int bestsplit[MAX_NRNODES+1];
int nodestatus[MAX_NRNODES+1];
int nodepop[MAX_NRNODES+1];
int nodestart[MAX_NRNODES+1];
int nodeclass[MAX_NRNODES+1];
int parent[MAX_NRNODES+1];
int treemap[2+1][MAX_NRNODES+1];

int ncts[MAX_NCLASS+1];
int nc[MAX_NCLASS+1];
int mtab[MAX_NCLASS+1][MAX_NCLASS+1];
int ncn[MAX_NEAR+1];
int its[MAX_NSAMPLE+1];
int jpur[MAX_NSAMPLE+1];
int npend[MAX_NCLASS+1];
int inear[MAX_NSAMPLE+1];

int nrcat[maxcat+1];
int kcat[maxcat+1];
int ncatsplit[maxcat+1];
int nbestcat[maxcat+1][MAX_NRNODES+1];

int ncp[MAX_NEAR+1];
int nodexb[MAX_NEAR+1][jbt+1];
int npcase[MAX_NEAR+1][jbt+1];
int ncount[MAX_NEAR+1][jbt+1];
int nod[MAX_NRNODES+1];

double prox[MAX_NEAR+1][MAX_NSAMPLE+1];
double y[MAX_NEAR+1];
double u[MAX_NEAR+1];

double dl[nscale0+1];
double xsc[MAX_NEAR+1][nscale0+1];
double red[MAX_NEAR+1];
double ee[MAX_NEAR+1];

double ev[MAX_NEAR+1][nscale0+1];
double ppr[MAX_NEAR+1];


string text = "";

float errtr,errts,tavg,er,randomu;
int mtry,n,m,mdimt,k,j,i,m1,jb,nuse,ndbigtree,jj,mr,n0,n1,n2,n3,n4,n5,n6,n7;

// const string TRAIN_FILE = "glass.tra";
// const string TEST_FILE  = "glass.tes";
// const string TRAIN_FILE = "satimage.tra";
const string TRAIN_FILE = "";
const string TEST_FILE  = "satimage.tes";

// ============================================================
// 函数前置声明（避免“找不到标识符”错误）
// ============================================================

// 将实数数组清零的辅助函数
void zervr(float rx[], int m1){
    for (int n = 1; n <= m1; n++) {
        rx[n] = 0.0f;
    }
}

void zerv(int ix[], int m1);
void zervr(float rx[], int m1);
template<int ROWS, int COLS> void zermr(float (&rx)[ROWS][COLS], int m1, int m2);
template<int ROWS, int COLS> void zermd(double (&rx)[ROWS][COLS], int m1, int m2);
template<int ROWS, int COLS> void zerm(int (&rx)[ROWS][COLS], int m1, int m2);


// 将二维双精度数组清零的辅助函数（模板版本）
template<int ROWS, int COLS>
void zermd(double (&rx)[ROWS][COLS], int m1, int m2){
    for (int j = 1; j <= m2; j++) {
        for (int i = 1; i <= m1; i++) {
            rx[i][j] = 0.0;
        }
    }
}

// 将二维整数数组清零的辅助函数（模板版本）
template<int ROWS, int COLS>
void zerm(int (&rx)[ROWS][COLS], int m1, int m2){
    for (int j = 1; j <= m2; j++) {
        for (int i = 1; i <= m1; i++) {
            rx[i][j] = 0;
        }
    }
}


void quicksort(float v[], int iperm[], int ii, int jj, int kk);
void roughfix(float x[][MAX_NSAMPLE+1], float v[], int ncase[], int mdim, int nsample,
              int cat[], float code, int nrcat[], int maxcat, float fillvals[]);
void xfill(float xts[][MAX_NTEST+1], int nsample, int mdim, float fillvals[], float code);
void createclass(float x[][MAX_NSAMPLE+1], int cl[], int ns, int nsample, int mdim);
void makea(float x[][MAX_NSAMPLE+1], int mdim, int nsample, int cat[], int isort[],
           float v[], int asave[][MAX_NSAMPLE+1], int b[][MAX_NSAMPLE+1], int mdimt,
           int msm[], float v5[], float v95[], int maxcat);
void moda(int asave[][MAX_NSAMPLE+1], int a[][MAX_NSAMPLE+1], int& nuse, int nsample, int mdim,
          int cat[], int maxcat, int ncase[], int jin[], int mdimt, int msm[]);
int irbit(unsigned int& iseed);
void catmaxr(int ncsplit, float tclasscat[][maxcat+1], float tclasspop[], int icat[],
             int nclass, int lcat, int maxcat, int ncatsplit[], float& critmax,
             float pdo, int& nhit, unsigned int& iseed);
void unpack(int l, int npack, int icat[]);
void catmax(float pdo, float tclasscat[][maxcat+1], float tclasspop[], int nclass, int lcat,
            int& ncatsp, float& critmax, int& nhit, int maxcat);
void findbestsplit(int a[][MAX_NSAMPLE+1], int b[][MAX_NSAMPLE+1], int cl[], int mdim, int nsample, int nclass, int cat[],
                   int ndstart, int ndend, float tclasspop[], float tclasscat[][maxcat+1], int& msplit, float& decsplit, int& nbest,
                   int ncase[], int& jstat, int mtry, float win[], float wr[], float wl[], int kcat[], int ncatsplit[], float xc[],
                   float dn[], float cp[], float cm[], int maxcat, int msm[], int mdimt, unsigned int& iseed, int ncsplit, int ncmax);
void movedata(int a[][MAX_NSAMPLE+1], int ta[], int mdim, int nsample, int ndstart, int ndend, int idmove[],
              int ncase[], int msplit, int cat[], int nbest, int& ndendl, int ncatsplit[],
              int maxcat, int mdimt, int msm[]);
void buildtree(int a[][MAX_NSAMPLE+1], int b[][MAX_NSAMPLE+1], int cl[], int cat[], int mdim, int nsample, int nclass,
               int treemap[][MAX_NRNODES+1], int bestvar[], int bestsplit[], int bestsplitnext[], float dgini[],
               int nodestatus[], int nodepop[], int nodestart[], float classpop[][MAX_NRNODES+1],
               float tclasspop[], float tclasscat[][maxcat+1], int ta[], int nrnodes,
               int idmove[], int ndsize, int ncase[], int parent[], int mtry, int nodeclass[],
               int& ndbigtree, float win[], float wr[], float wl[], int& nuse, int kcat[], int ncatsplit[],
               float xc[], float dn[], float cp[], float cm[], int maxcat,
               int* nbestcat, int msm[], int mdimt, unsigned int& iseed, int ncsplit, int ncmax);
void xtranslate(float x[][MAX_NSAMPLE+1], int mdim, int nrnodes, int nsample, int bestvar[],
                int bestsplit[], int bestsplitnext[], float xbestsplit[], int nodestatus[],
                int cat[], int ndbigtree);
void getweights(float x[][MAX_NSAMPLE+1], int nsample, int mdim, int treemap[][MAX_NRNODES+1], int nodestatus[],
                float xbestsplit[], int bestvar[], int nrnodes, int ndbigtree,
                int cat[], int maxcat, int* nbestcat,
                int jin[], float win[], float tw[], float tn[], float tnodewt[]);
void testreebag(float x[][MAX_NSAMPLE+1], int nsample, int mdim, int treemap[][MAX_NRNODES+1], int nodestatus[],
                float xbestsplit[], int bestvar[], int nodeclass[], int nrnodes, int ndbigtree, int kpop[],
                int cat[], int jtr[], int nodextr[], int maxcat, int* nbestcat,
                float rpop[], float dgini[], float tgini[], int jin[], float wtx[]);
void testreelite(float xts[][MAX_NTEST+1], int ntest, int mdim, int treemap[][MAX_NRNODES+1], int nodestatus[],
                 float xbestsplit[], int bestvar[], int nodeclass[], int nrnodes, int ndbigtree,
                 int cat[], int jts[], int maxcat, int* nbestcat, int nodexts[]);
void comperrtr(float q[][MAX_NSAMPLE+1], int cl[], int nsample, int nclass, float& errtr,
               float tmiss[], int nc[], int jest[], int out[]);
void comperrts(float qts[][MAX_NTEST+1], int clts[], int ntest, int nclass, float& errts,
               float tmissts[], int ncts[], int jests[], int labelts);
void varimp(float x[][MAX_NSAMPLE+1], int nsample, int mdim, int cl[], int nclass, int jin[], int jtr[], int impn,
            int interact, int msm[], int mdimt, float qimp[], float qimpm[][MAX_MDIM+1], float avimp[], float sqsd[],
            int treemap[][MAX_NRNODES+1], int nodestatus[], float xbestsplit[], int bestvar[], int nodeclass[], int nrnodes,
            int ndbigtree, int cat[], int jvr[], int nodexvr[], int maxcat, int* nbestcat, float tnodewt[],
            int nodextr[], int joob[], int pjoob[], int iv[]);
void finishimp(int mdim, float sqsd[], float avimp[], float signif[], float zscore[],
               int jbt, int mdimt, int msm[]);
float erfcc(float x);

// ============================================================
// 随机数生成函数
// ============================================================
float getRandomU() {
    return (float)rand() / ((float)RAND_MAX + 1.0f);
}

// ============================================================
// 扫描文件：确定行数和列数
// ============================================================
int count_columns_and_rows(const string& filename, int& nrows, int& ncols) {
    ifstream file(filename.c_str());
    if (!file.is_open()) {
        cerr << "Cannot open " << filename << endl;
        return -1;
    }
    
    string line;
    nrows = 0;
    ncols = -1;
    while (getline(file, line)) {
        if (line.empty()) continue;
        istringstream iss(line);
        int count = 0;
        float val;
        while (iss >> val) {
            count++;
        }
        if (ncols == -1) {
            ncols = count;
        } else if (count != ncols) {
            cerr << "Inconsistent column count in " << filename 
                 << " at row " << nrows + 1 << endl;
            return -1;
        }
        nrows++;
    }
    file.close();
    return 0;
}

// ============================================================
// 扫描文件：确定类别数
// ============================================================
int count_classes(const string& filename, int ncols) {
    ifstream file(filename.c_str());
    if (!file.is_open()) {
        cerr << "Cannot open " << filename << endl;
        return -1;
    }
    
    int max_class = 0;
    string line;
    while (getline(file, line)) {
        if (line.empty()) continue;
        istringstream iss(line);
        float val;
        for (int i = 0; i < ncols - 1; i++) {
            iss >> val;
        }
        int label;
        iss >> label;
        if (label > max_class) {
            max_class = label;
        }
    }
    file.close();
    return max_class;
}

// 参数检查函数
void checkin(
    int labelts, int labeltr, int nclass, int lookcls, int jclasswt,
    int mselect, int mdim2nd, int mdim, int imp, int impn, int interact,
    int nprox, int nrnn, int nsample, int noutlier, int nscale, int nprot,
    int missfill, int iviz, int isaverf, int irunrf, int isavepar, int ireadpar,
    int isavefill, int ireadfill, int isaveprox, int ireadprox,
    int isumout, int idataout, int impfastout, int impout, int interout,
    int iprotout, int iproxout, int iscaleout, int ioutlierout,
    int cat[], int maxcat, int cl[]){
    if (labelts != 0 && labelts != 1) { cout << "error labelts " << labelts << endl; exit(1); }
    if (labeltr != 0 && labeltr != 1) { cout << "error labeltr " << labeltr << endl; exit(1); }
    if (labeltr == 0 && nclass != 2) { cout << "error, nclass should be 2 if labeltr=0" << endl; exit(1); }
    if (lookcls != 0 && lookcls != 1) { cout << "error lookcls " << lookcls << endl; exit(1); }
    if (jclasswt != 0 && jclasswt != 1) { cout << "error jclasswt " << jclasswt << endl; exit(1); }
    if (mselect != 0 && mselect != 1) { cout << "error mselect " << mselect << endl; exit(1); }
    if (mdim2nd < 0 || mdim2nd > mdim) { cout << "error mdim2nd " << mdim2nd << endl; exit(1); }
    if (imp != 0 && imp != 1) { cout << "error imp " << imp << endl; exit(1); }
    if (impn != 0 && impn != 1) { cout << "error impn " << impn << endl; exit(1); }
    if (interact != 0 && interact != 1) { cout << "error interact " << interact << endl; exit(1); }
    if (nprox < 0 || nprox > 1) { cout << "error nprox " << nprox << endl; exit(1); }
    if (nrnn < 0 || nrnn > nsample) { cout << "error - nrnn " << nrnn << endl; exit(1); }
    if (noutlier < 0 || noutlier > 2) { cout << "error - noutlier " << noutlier << endl; exit(1); }
    if (nscale < 0 || nscale > mdim) { cout << "error - nscale " << nscale << endl; exit(1); }
    if (nprot < 0 || nprot > nsample) { cout << "error - nprot " << nprot << endl; exit(1); }
    if (missfill < 0 || missfill > 2) { cout << "error missfill " << missfill << endl; exit(1); }
    if (iviz != 0 && iviz != 1) { cout << "error iviz " << iviz << endl; exit(1); }
    if (iviz == 1 && impn != 1) { cout << "error iviz=1 and impn=" << impn << endl; exit(1); }
    if (iviz == 1 && imp != 1) { cout << "error iviz=1 and imp=" << imp << endl; exit(1); }
    if (iviz == 1 && nprox != 1) { cout << "error iviz=1 and nprox=" << nprox << endl; exit(1); }
    if (iviz == 1 && nscale != 3) { cout << "error iviz=1 and nscale=" << nscale << endl; exit(1); }
    if (isaverf != 0 && isaverf != 1) { cout << "error isaverf " << isaverf << endl; exit(1); }
    if (isaverf == 1 && missfill == 2) { cout << "error - only rough fix can be saved" << endl; exit(1); }
    if (irunrf != 0 && irunrf != 1) { cout << "error irunrf " << irunrf << endl; exit(1); }
    if (isavepar != 0 && isavepar != 1) { cout << "error isavepar " << isavepar << endl; exit(1); }
    if (ireadpar != 0 && ireadpar != 1) { cout << "error ireadpar " << ireadpar << endl; exit(1); }
    if (isavefill != 0 && isavefill != 1) { cout << "error isavefill " << isavefill << endl; exit(1); }
    if (ireadfill != 0 && ireadfill != 1) { cout << "error ireadfill " << ireadfill << endl; exit(1); }
    if (isaveprox != 0 && isaveprox != 1) { cout << "error isaveprox " << isaveprox << endl; exit(1); }
    if (ireadprox != 0 && ireadprox != 1) { cout << "error ireadprox " << ireadprox << endl; exit(1); }
    if (isumout < 0 || isumout > 1) { cout << "error isumout " << isumout << endl; exit(1); }
    if (idataout < 0 || idataout > 2) { cout << "error idataout " << idataout << endl; exit(1); }
    if (impfastout < 0 || impfastout > 1) { cout << "error impfastout " << impfastout << endl; exit(1); }
    if (impout < 0 || impout > 2) { cout << "error impout " << impout << endl; exit(1); }
    if (interout < 0 || interout > 2) { cout << "error interout " << interout << endl; exit(1); }
    if (iprotout < 0 || iprotout > 2) { cout << "error iprotout " << iprotout << endl; exit(1); }
    if (iproxout < 0 || iproxout > 2) { cout << "error iproxout " << iproxout << endl; exit(1); }
    if (iscaleout < 0 || iscaleout > 1) { cout << "error iscaleout " << iscaleout << endl; exit(1); }
    if (ioutlierout < 0 || ioutlierout > 2) { cout << "error ioutlierout " << ioutlierout << endl; exit(1); }
    if (noutlier > 0 && nprox == 0) { cout << "error - noutlier>0 and nprox=0" << endl; exit(1); }
    if (nscale > 0 && nprox == 0) { cout << "error - nscale>0 and nprox=0" << endl; exit(1); }
    if (nprot > 0 && nprox == 0) { cout << "error - nprot>0 and nprox=0" << endl; exit(1); }
    if (mdim2nd > 0 && imp == 0) { cout << "error - mdim2nd>0 and imp=0" << endl; exit(1); }
    if (impn > 0 && imp == 0) { cout << "error - impn>0 and imp=0" << endl; exit(1); }
    for (int m = 1; m <= mdim; m++) {
        if (cat[m] > maxcat) { cout << "error in cat " << m << " " << cat[m] << endl; exit(1); }
    }
    if (labeltr == 1) {
        for (int n = 1; n <= nsample; n++) {
            if (cl[n] < 1 || cl[n] > nclass) { cout << "error in class label " << n << " " << cl[n] << endl; exit(1); }
        }
    }
}

// 将整数数组初始化为0
void zerv(int ix[], int m1) {
    for (int n = 1; n <= m1; n++) {
        ix[n] = 0;
    }
}

// 快速排序子程序
void quicksort(float v[], int iperm[], int ii, int jj, int kk){
    int t, tt;
    float vt, vtt;
    int iu[32], il[32];
    int m, i, j, k, ij, l;
    
    m = 1;
    i = ii;
    j = jj;
    
label_10: if (i >= j) goto label_80;
    
label_20: k = i;
    ij = (j + i) / 2;
    t = iperm[ij];
    vt = v[ij];
    
    if (v[i] <= vt) goto label_30;
    iperm[ij] = iperm[i];
    iperm[i] = t;
    t = iperm[ij];
    v[ij] = v[i];
    v[i] = vt;
    vt = v[ij];
    
label_30: l = j;
    if (v[j] >= vt) goto label_50;
    iperm[ij] = iperm[j];
    iperm[j] = t;
    t = iperm[ij];
    v[ij] = v[j];
    v[j] = vt;
    vt = v[ij];
    
    if (v[i] <= vt) goto label_50;
    iperm[ij] = iperm[i];
    iperm[i] = t;
    t = iperm[ij];
    v[ij] = v[i];
    v[i] = vt;
    vt = v[ij];
    goto label_50;
    
label_40: iperm[l] = iperm[k];
    iperm[k] = tt;
    v[l] = v[k];
    v[k] = vtt;
    
label_50: l = l - 1;
    if (v[l] > vt) goto label_50;
    tt = iperm[l];
    vtt = v[l];
    
label_60: k = k + 1;
    if (v[k] < vt) goto label_60;
    if (k <= l) goto label_40;
    
    if (l - i <= j - k) goto label_70;
    il[m] = i;
    iu[m] = l;
    i = k;
    m = m + 1;
    goto label_90;
    
label_70: il[m] = k;
    iu[m] = j;
    j = l;
    m = m + 1;
    goto label_90;
    
label_80: m = m - 1;
    if (m == 0) return;
    i = il[m];
    j = iu[m];
    
label_90: if (j - i > 10) goto label_20;
    if (i == ii) goto label_10;
    i = i - 1;
    
label_100: i = i + 1;
    if (i == j) goto label_80;
    t = iperm[i + 1];
    vt = v[i + 1];
    if (v[i] <= vt) goto label_100;
    k = i;
    
label_110: iperm[k + 1] = iperm[k];
    v[k + 1] = v[k];
    k = k - 1;
    if (vt < v[k]) goto label_110;
    iperm[k + 1] = t;
    v[k + 1] = vt;
    goto label_100;
}

// 粗略填充缺失值
void roughfix(float x[][MAX_NSAMPLE+1], float v[], int ncase[], int mdim, int nsample, 
              int cat[], float code, int nrcat[], int maxcat, float fillvals[]){
    int nt, jmax, lcat, nmax;
    float rmed;
    
    for (int m = 1; m <= mdim; m++) {
        if (cat[m] == 1) {
            nt = 0;
            for (int n = 1; n <= nsample; n++) {
                if (fabs(x[m][n] - code) >= 8.232e-11f) {
                    nt++;
                    v[nt] = x[m][n];
                }
            }
            quicksort(v, ncase, 1, nt, nsample);
            if (nt > 0) {
                rmed = v[(nt + 1) / 2];
            } else {
                rmed = 0.0f;
            }
            fillvals[m] = rmed;
        } else {
            lcat = cat[m];
            for (int idx = 1; idx <= maxcat; idx++) {
                nrcat[idx] = 0;
            }
            for (int n = 1; n <= nsample; n++) {
                if (fabs(x[m][n] - code) >= 8.232e-11f) {
                    int idx = (int)(x[m][n] + 0.5f);
                    nrcat[idx]++;
                }
            }
            nmax = 0;
            jmax = 1;
            for (int idx = 1; idx <= lcat; idx++) {
                if (nrcat[idx] > nmax) {
                    nmax = nrcat[idx];
                    jmax = idx;
                }
            }
            fillvals[m] = (float)jmax;
        }
    }
    
    for (int n = 1; n <= nsample; n++) {
        for (int m = 1; m <= mdim; m++) {
            if (fabs(x[m][n] - code) < 8.232e-11f) {
                x[m][n] = fillvals[m];
            }
        }
    }
}

// 功能：用填充值替换数组中的缺失值
void xfill(float xts[][MAX_NTEST+1], int nsample, int mdim, float fillvals[], float code){
    for (int n = 1; n <= nsample; n++) {
        for (int m = 1; m <= mdim; m++) {
            if (fabs(xts[m][n] - code) < 8.232e-11f) {
                xts[m][n] = fillvals[m];
            }
        }
    }
}

// 创建分类数据
void createclass(float x[][MAX_NSAMPLE+1], int cl[], int ns, int nsample, int mdim){
    int n, m, k;
    for (n = 1; n <= ns; n++) cl[n] = 1;
    for (n = ns + 1; n <= nsample; n++) cl[n] = 2;
    for (n = ns + 1; n <= nsample; n++) {
        for (m = 1; m <= mdim; m++) {
            k = (int)(getRandomU() * ns);
            if (k < ns) k = k + 1;
            x[m][n] = x[m][k];
        }
    }
}

// 将二维双精度数组清零
void zermd(double rx[][MAX_NSAMPLE+1], int m1, int m2){
    for (int j = 1; j <= m2; j++) {
        for (int i = 1; i <= m1; i++) {
            rx[i][j] = 0.0;
        }
    }
}

// 将二维整数数组清零
void zerm(int rx[][MAX_NRNODES+1], int m1, int m2){
    for (int j = 1; j <= m2; j++) {
        for (int i = 1; i <= m1; i++) {
            rx[i][j] = 0;
        }
    }
}

// makea 子程序
void makea(float x[][MAX_NSAMPLE+1], int mdim, int nsample, int cat[], int isort[], 
           float v[], int asave[][MAX_NSAMPLE+1], int b[][MAX_NSAMPLE+1], int mdimt,
           int msm[], float v5[], float v95[], int maxcat){
    int k, mvar, n, n1, n2, ncat, jj;
    for (k = 1; k <= mdimt; k++) {
        mvar = msm[k];
        if (cat[mvar] == 1) {
            for (n = 1; n <= nsample; n++) {
                v[n] = x[mvar][n];
                isort[n] = n;
            }
            quicksort(v, isort, 1, nsample, nsample);
            n1 = (int)(0.05f * nsample + 0.5f);
            if (n1 < 1) n1 = 1;
            v5[mvar] = v[n1];
            n2 = (int)(0.95f * nsample + 0.5f);
            if (n2 > nsample) n2 = nsample;
            v95[mvar] = v[n2];
            for (n = 1; n <= nsample - 1; n++) {
                n1 = isort[n];
                n2 = isort[n + 1];
                asave[mvar][n] = n1;
                if (n == 1) b[mvar][n1] = 1;
                if (v[n] < v[n + 1]) {
                    b[mvar][n2] = b[mvar][n1] + 1;
                } else {
                    b[mvar][n2] = b[mvar][n1];
                }
            }
            asave[mvar][nsample] = isort[nsample];
        } else {
            for (ncat = 1; ncat <= nsample; ncat++) {
                jj = (int)(x[mvar][ncat] + 0.5f);
                asave[mvar][ncat] = jj;
            }
        }
    }
}

// moda 子程序
void moda(int asave[][MAX_NSAMPLE+1], int a[][MAX_NSAMPLE+1], int& nuse, int nsample, int mdim, 
          int cat[], int maxcat, int ncase[], int jin[], int mdimt, int msm[]){
    int n, jj, m, k, nt, j;
    nuse = 0;
    for (n = 1; n <= nsample; n++) {
        for (k = 1; k <= mdimt; k++) {
            m = msm[k];
            a[m][n] = asave[m][n];
        }
        if (jin[n] >= 1) nuse++;
    }
    for (jj = 1; jj <= mdimt; jj++) {
        m = msm[jj];
        if (cat[m] == 1) {
            k = 1;
            nt = 1;
            while (k <= nsample && nt <= nuse) {
                if (jin[a[m][k]] >= 1) {
                    a[m][nt] = a[m][k];
                    k++;
                } else {
                    bool found = false;
                    for (j = 1; j <= nsample - k; j++) {
                        if (jin[a[m][k + j]] >= 1) {
                            a[m][nt] = a[m][k + j];
                            k = k + j + 1;
                            found = true;
                            break;
                        }
                    }
                    if (!found) break;
                }
                nt++;
            }
        }
    }
    if (maxcat > 1) {
        k = 1;
        nt = 1;
        while (k <= nsample && nt <= nuse) {
            if (jin[k] >= 1) {
                ncase[nt] = k;
                k++;
            } else {
                bool found = false;
                for (jj = 1; jj <= nsample - k; jj++) {
                    if (jin[k + jj] >= 1) {
                        ncase[nt] = k + jj;
                        k = k + jj + 1;
                        found = true;
                        break;
                    }
                }
                if (!found) break;
            }
            nt++;
        }
    }
}

// 随机位生成函数
int irbit(unsigned int& iseed){
    const unsigned int ib1 = 1;
    const unsigned int ib2 = 2;
    const unsigned int ib5 = 16;
    const unsigned int ib18 = 131072;
    const unsigned int mask = ib1 + ib2 + ib5;
    int result;
    if ((iseed & ib18) != 0) {
        iseed = ((iseed ^ mask) << 1) | ib1;
        result = 1;
    } else {
        iseed = (iseed << 1) & (~ib1);
        result = 0;
    }
    return result;
}

// 随机分割选择子程序
void catmaxr(int ncsplit, float tclasscat[][maxcat+1], float tclasspop[], int icat[], 
             int nclass, int lcat, int maxcat, int ncatsplit[], float& critmax, 
             float pdo, int& nhit, unsigned int& iseed){
    float tmpclass[101];
    float pln, pld, prn, tdec;
    int j, n, k;
    nhit = 0;
    for (n = 1; n <= ncsplit; n++) {
        for (k = 1; k <= lcat; k++) {
            icat[k] = irbit(iseed);
        }
        for (j = 1; j <= nclass; j++) {
            tmpclass[j] = 0.0f;
            for (k = 1; k <= lcat; k++) {
                if (icat[k] == 1) tmpclass[j] = tmpclass[j] + tclasscat[j][k];
            }
        }
        pln = 0.0f; pld = 0.0f;
        for (j = 1; j <= nclass; j++) {
            pln = pln + tmpclass[j] * tmpclass[j];
            pld = pld + tmpclass[j];
        }
        prn = 0.0f;
        for (j = 1; j <= nclass; j++) {
            tmpclass[j] = tclasspop[j] - tmpclass[j];
            prn = prn + tmpclass[j] * tmpclass[j];
        }
        if (pld > 0.0f && (pdo - pld) > 0.0f) {
            tdec = (pln / pld) + (prn / (pdo - pld));
        } else {
            tdec = 0.0f;
        }
        if (tdec > critmax) {
            critmax = tdec;
            nhit = 1;
            for (k = 1; k <= lcat; k++) ncatsplit[k] = icat[k];
        }
    }
}

// 解包
void unpack(int l, int npack, int icat[]){
    int n, j, k;
    if (l > 32) { cout << "error in unpack, l=" << l << endl; exit(1); }
    for (j = 1; j <= 32; j++) icat[j] = 0;
    n = npack;
    icat[1] = n % 2;
    for (k = 2; k <= l; k++) {
        n = (n - icat[k-1]) / 2;
        icat[k] = n % 2;
    }
}

// 分类变量最优分割
void catmax(float pdo, float tclasscat[][maxcat+1], float tclasspop[], int nclass, int lcat,
            int& ncatsp, float& critmax, int& nhit, int maxcat){
    float tmpclass[101];
    int icat[33];
    float pln, pld, prn, tdec;
    int n, j, l;
    nhit = 0;
    if (lcat > 32) { cout << "Error in catmax: lcat=" << lcat << " > 32" << endl; return; }
    int maxSplits = (1 << (lcat - 1)) - 1;
    for (n = 1; n <= maxSplits; n++) {
        unpack(lcat, n, icat);
        for (j = 1; j <= nclass; j++) {
            tmpclass[j] = 0.0f;
            for (l = 1; l <= lcat; l++) {
                if (icat[l] == 1) tmpclass[j] = tmpclass[j] + tclasscat[j][l];
            }
        }
        pln = 0.0f; pld = 0.0f;
        for (j = 1; j <= nclass; j++) {
            pln = pln + tmpclass[j] * tmpclass[j];
            pld = pld + tmpclass[j];
        }
        prn = 0.0f;
        for (j = 1; j <= nclass; j++) {
            tmpclass[j] = tclasspop[j] - tmpclass[j];
            prn = prn + tmpclass[j] * tmpclass[j];
        }
        if (pld > 0.0f && (pdo - pld) > 0.0f) {
            tdec = (pln / pld) + (prn / (pdo - pld));
        } else {
            tdec = 0.0f;
        }
        if (tdec > critmax) {
            critmax = tdec;
            ncatsp = n;
            nhit = 1;
        }
    }
}

// 寻找最佳分割点
void findbestsplit(int a[][MAX_NSAMPLE+1], int b[][MAX_NSAMPLE+1], int cl[], int mdim, int nsample, int nclass, int cat[],
                   int ndstart, int ndend, float tclasspop[], float tclasscat[][maxcat+1], int& msplit, float& decsplit, int& nbest,
                   int ncase[], int& jstat, int mtry, float win[], float wr[], float wl[], int kcat[], int ncatsplit[], float xc[],
                   float dn[], float cp[], float cm[], int maxcat, int msm[], int mdimt, unsigned int& iseed, int ncsplit, int ncmax){
    int i, j, k, mv, mvar, nc, lcat, nnz, nhit, ncatsp, nsp;
    float pno, pdo, rrn, rrd, rln, rld, u, crit0, critmax, crit, su;
    int icat[33];
    pno = 0.0f;
    pdo = 0.0f;
    for (j = 1; j <= nclass; j++) {
        pno = pno + tclasspop[j] * tclasspop[j];
        pdo = pdo + tclasspop[j];
    }
    crit0 = pno / pdo;
    jstat = 0;
    critmax = -1.0e20f;
    for (mv = 1; mv <= mtry; mv++) {
        k = (int)(mdimt * getRandomU()) + 1;
        mvar = msm[k];
        if (cat[mvar] == 1) {
            rrn = pno;
            rrd = pdo;
            rln = 0.0f;
            rld = 0.0f;
            for (j = 1; j <= nclass; j++) wl[j] = 0.0f;
            for (j = 1; j <= nclass; j++) wr[j] = tclasspop[j];
            for (nsp = ndstart; nsp <= ndend - 1; nsp++) {
                nc = a[mvar][nsp];
                u = win[nc];
                k = cl[nc];
                rln = rln + u * (2 * wl[k] + u);
                rrn = rrn + u * (-2 * wr[k] + u);
                rld = rld + u;
                rrd = rrd - u;
                wl[k] = wl[k] + u;
                wr[k] = wr[k] - u;
                if (b[mvar][nc] < b[mvar][a[mvar][nsp + 1]]) {
                    if (rrd > 1.0e-5f && rld > 1.0e-5f) {
                        crit = (rln / rld) + (rrn / rrd);
                        if (crit > critmax) {
                            nbest = nsp;
                            critmax = crit;
                            msplit = mvar;
                        }
                    }
                }
            }
        } else {
            lcat = cat[mvar];
            for (j = 1; j <= nclass; j++) {
                for (i = 1; i <= maxcat; i++) {
                    tclasscat[j][i] = 0.0f;
                }
            }
            for (nsp = ndstart; nsp <= ndend; nsp++) {
                nc = ncase[nsp];
                k = a[mvar][ncase[nsp]];
                tclasscat[cl[nc]][k] = tclasscat[cl[nc]][k] + win[nc];
            }
            nnz = 0;
            for (i = 1; i <= lcat; i++) {
                su = 0.0f;
                for (j = 1; j <= nclass; j++) {
                    su = su + tclasscat[j][i];
                }
                dn[i] = su;
                nnz = nnz + 1;
            }
            if (nnz == 1) {
                critmax = -1.0e25f;
                continue;
            }
            if (lcat < ncmax) {
                catmax(pdo, tclasscat, tclasspop, nclass, lcat, ncatsp, critmax, nhit, maxcat);
                if (nhit == 1) {
                    msplit = mvar;
                    unpack(lcat, ncatsp, icat);
                    for (k = 1; k <= maxcat; k++) ncatsplit[k] = 0;
                    for (k = 1; k <= lcat; k++) ncatsplit[k] = icat[k];
                }
            } else {
                catmaxr(ncsplit, tclasscat, tclasspop, icat, nclass, lcat, maxcat, ncatsplit, critmax, pdo, nhit, iseed);
                if (nhit == 1) msplit = mvar;
            }
        }
    }
    decsplit = critmax - crit0;
    if (critmax < -1.0e10f) jstat = 1;
}

// 移动数据
void movedata(int a[][MAX_NSAMPLE+1], int ta[], int mdim, int nsample, int ndstart, int ndend, int idmove[],
              int ncase[], int msplit, int cat[], int nbest, int& ndendl, int ncatsplit[], 
              int maxcat, int mdimt, int msm[]){
    int nsp, nc, ms, msh, k, n, ih;
    if (cat[msplit] == 1) {
        for (nsp = ndstart; nsp <= nbest; nsp++) {
            nc = a[msplit][nsp];
            idmove[nc] = 1;
        }
        for (nsp = nbest + 1; nsp <= ndend; nsp++) {
            nc = a[msplit][nsp];
            idmove[nc] = 0;
        }
        ndendl = nbest;
    } else {
        ndendl = ndstart - 1;
        for (nsp = ndstart; nsp <= ndend; nsp++) {
            nc = ncase[nsp];
            if (ncatsplit[a[msplit][nc]] == 1) {
                idmove[nc] = 1;
                ndendl = ndendl + 1;
            } else {
                idmove[nc] = 0;
            }
        }
    }
    for (ms = 1; ms <= mdimt; ms++) {
        msh = msm[ms];
        if (cat[msh] == 1) {
            k = ndstart - 1;
            for (n = ndstart; n <= ndend; n++) {
                ih = a[msh][n];
                if (idmove[ih] == 1) {
                    k = k + 1;
                    ta[k] = a[msh][n];
                }
            }
            for (n = ndstart; n <= ndend; n++) {
                ih = a[msh][n];
                if (idmove[ih] == 0) {
                    k = k + 1;
                    ta[k] = a[msh][n];
                }
            }
            for (k = ndstart; k <= ndend; k++) a[msh][k] = ta[k];
        }
    }
    if (cat[msplit] == 1) {
        for (n = ndstart; n <= ndend; n++) ncase[n] = a[msplit][n];
    } else {
        k = ndstart - 1;
        for (n = ndstart; n <= ndend; n++) {
            if (idmove[ncase[n]] == 1) {
                k = k + 1;
                ta[k] = ncase[n];
            }
        }
        for (n = ndstart; n <= ndend; n++) {
            if (idmove[ncase[n]] == 0) {
                k = k + 1;
                ta[k] = ncase[n];
            }
        }
        for (k = ndstart; k <= ndend; k++) ncase[k] = ta[k];
    }
}

// 构建决策树
void buildtree(int a[][MAX_NSAMPLE+1], int b[][MAX_NSAMPLE+1], int cl[], int cat[], int mdim, int nsample, int nclass,
               int treemap[][MAX_NRNODES+1], int bestvar[], int bestsplit[], int bestsplitnext[], float dgini[],
               int nodestatus[], int nodepop[], int nodestart[], float classpop[][MAX_NRNODES+1],
               float tclasspop[], float tclasscat[][maxcat+1], int ta[], int nrnodes,
               int idmove[], int ndsize, int ncase[], int parent[], int mtry, int nodeclass[],
               int& ndbigtree, float win[], float wr[], float wl[], int& nuse, int kcat[], int ncatsplit[],
               float xc[], float dn[], float cp[], float cm[], int maxcat,
               int* nbestcat, int msm[], int mdimt, unsigned int& iseed, int ncsplit, int ncmax){
    int j, ncur, kbuild, ndstart, ndend, jstat;
    int msplit, nbest;
    int lcat, i, kn, k, n, ndendl, nc;
    float decsplit, popt1, popt2, pp;
    for (j = 1; j <= nrnodes; j++) {
        nodestatus[j] = 0;
        nodestart[j] = 0;
        nodepop[j] = 0;
    }
    for (j = 1; j <= nrnodes; j++) {
        for (i = 1; i <= nclass; i++) classpop[i][j] = 0.0f;
    }
    for (j = 1; j <= nrnodes; j++) {
        treemap[1][j] = 0;
        treemap[2][j] = 0;
    }
    for (j = 1; j <= nrnodes; j++) {
        for (i = 1; i <= maxcat; i++) {
            nbestcat[(i-1) * nrnodes + (j-1)] = 0;
        }
    }
    for (j = 1; j <= nclass; j++) classpop[j][1] = tclasspop[j];
    ncur = 1;
    nodestart[1] = 1;
    nodepop[1] = nuse;
    nodestatus[1] = 2;
    for (kbuild = 1; kbuild <= nrnodes; kbuild++) {
        if (kbuild > ncur) goto label_50;
        if (nodestatus[kbuild] != 2) continue;
        ndstart = nodestart[kbuild];
        ndend = ndstart + nodepop[kbuild] - 1;
        for (j = 1; j <= nclass; j++) tclasspop[j] = classpop[j][kbuild];
        jstat = 0;
        findbestsplit(a, b, cl, mdim, nsample, nclass, cat,
                      ndstart, ndend, tclasspop, tclasscat, msplit, decsplit, nbest,
                      ncase, jstat, mtry, win, wr, wl, kcat, ncatsplit, xc, dn,
                      cp, cm, maxcat, msm, mdimt, iseed, ncsplit, ncmax);
        if (jstat == 1) {
            nodestatus[kbuild] = -1;
            continue;
        } else {
            bestvar[kbuild] = msplit;
            dgini[kbuild] = decsplit;
            if (cat[msplit] == 1) {
                bestsplit[kbuild] = a[msplit][nbest];
                bestsplitnext[kbuild] = a[msplit][nbest + 1];
            } else {
                lcat = cat[msplit];
                for (i = 1; i <= lcat; i++) {
                    nbestcat[(i-1) * nrnodes + (kbuild-1)] = ncatsplit[i];
                }
            }
        }
        movedata(a, ta, mdim, nsample, ndstart, ndend, idmove, ncase,
                 msplit, cat, nbest, ndendl, ncatsplit, maxcat, mdimt, msm);
        nodepop[ncur + 1] = ndendl - ndstart + 1;
        nodepop[ncur + 2] = ndend - ndendl;
        nodestart[ncur + 1] = ndstart;
        nodestart[ncur + 2] = ndendl + 1;
        for (n = ndstart; n <= ndendl; n++) {
            nc = ncase[n];
            j = cl[nc];
            classpop[j][ncur + 1] = classpop[j][ncur + 1] + win[nc];
        }
        for (n = ndendl + 1; n <= ndend; n++) {
            nc = ncase[n];
            j = cl[nc];
            classpop[j][ncur + 2] = classpop[j][ncur + 2] + win[nc];
        }
        nodestatus[ncur + 1] = 2;
        nodestatus[ncur + 2] = 2;
        if (nodepop[ncur + 1] <= ndsize) nodestatus[ncur + 1] = -1;
        if (nodepop[ncur + 2] <= ndsize) nodestatus[ncur + 2] = -1;
        popt1 = 0; popt2 = 0;
        for (j = 1; j <= nclass; j++) {
            popt1 = popt1 + classpop[j][ncur + 1];
            popt2 = popt2 + classpop[j][ncur + 2];
        }
        for (j = 1; j <= nclass; j++) {
            if (fabs(classpop[j][ncur + 1] - popt1) < 8.232e-11f) nodestatus[ncur + 1] = -1;
            if (fabs(classpop[j][ncur + 2] - popt2) < 8.232e-11f) nodestatus[ncur + 2] = -1;
        }
        treemap[1][kbuild] = ncur + 1;
        treemap[2][kbuild] = ncur + 2;
        parent[ncur + 1] = kbuild;
        parent[ncur + 2] = kbuild;
        nodestatus[kbuild] = 1;
        ncur = ncur + 2;
        if (ncur >= nrnodes) goto label_50;
    }
label_50:
    ndbigtree = nrnodes;
    for (k = nrnodes; k >= 1; k--) {
        if (nodestatus[k] == 0) {
            ndbigtree = ndbigtree - 1;
            nodestatus[k] = -1;
            nodeclass[k] = 1;
        }
        if (nodestatus[k] == 2) nodestatus[k] = -1;
    }
    for (kn = 1; kn <= ndbigtree; kn++) {
        if (nodestatus[kn] == -1) {
            pp = 0;
            for (j = 1; j <= nclass; j++) {
                if (classpop[j][kn] > pp) {
                    nodeclass[kn] = j;
                    pp = classpop[j][kn];
                }
            }
        }
    }
}

// 转换分割点
void xtranslate(float x[][MAX_NSAMPLE+1], int mdim, int nrnodes, int nsample, int bestvar[],
                int bestsplit[], int bestsplitnext[], float xbestsplit[], int nodestatus[], 
                int cat[], int ndbigtree){
    int k, m;
    int count = 0;
    cout << "Translating split points to actual x values..." << endl;
    for (k = 1; k <= ndbigtree; k++) {
        if (nodestatus[k] == 1) {
            m = bestvar[k];
            if (cat[m] == 1) {
                xbestsplit[k] = (x[m][bestsplit[k]] + x[m][bestsplitnext[k]]) / 2.0f;
                count++;
                if (count <= 10) {
                    cout << "  Node " << k << ": var=" << m 
                         << ", split values: " << x[m][bestsplit[k]] 
                         << " and " << x[m][bestsplitnext[k]]
                         << " -> avg=" << xbestsplit[k] << endl;
                }
            } else {
                xbestsplit[k] = (float)bestsplit[k];
                count++;
                if (count <= 10) {
                    cout << "  Node " << k << ": var=" << m 
                         << ", categorical split=" << bestsplit[k]
                         << " -> " << xbestsplit[k] << endl;
                }
            }
        }
    }
    cout << "Translated " << count << " split points" << endl;
}

// 计算节点权重
void getweights(float x[][MAX_NSAMPLE+1], int nsample, int mdim, int treemap[][MAX_NRNODES+1], int nodestatus[],
                float xbestsplit[], int bestvar[], int nrnodes, int ndbigtree,
                int cat[], int maxcat, int* nbestcat,
                int jin[], float win[], float tw[], float tn[], float tnodewt[]){
    int jcat, n, kt, k, m;
    for (k = 1; k <= ndbigtree; k++) {
        tw[k] = 0.0f;
        tn[k] = 0.0f;
    }
    for (n = 1; n <= nsample; n++) {
        if (jin[n] >= 1) {
            kt = 1;
            for (k = 1; k <= ndbigtree; k++) {
                if (nodestatus[kt] == -1) {
                    tw[kt] = tw[kt] + win[n];
                    tn[kt] = tn[kt] + jin[n];
                    break;
                }
                m = bestvar[kt];
                if (cat[m] == 1) {
                    if (x[m][n] <= xbestsplit[kt]) {
                        kt = treemap[1][kt];
                    } else {
                        kt = treemap[2][kt];
                    }
                } else {
                    jcat = (int)(x[m][n] + 0.5f);
                    if (nbestcat[(jcat-1) * nrnodes + (kt-1)] == 1) {
                        kt = treemap[1][kt];
                    } else {
                        kt = treemap[2][kt];
                    }
                }
            }
        }
    }
    for (n = 1; n <= ndbigtree; n++) {
        if (nodestatus[n] == -1) {
            if (tn[n] > 0) {
                tnodewt[n] = tw[n] / tn[n];
            } else {
                tnodewt[n] = 0.0f;
            }
        }
    }
}

// 用决策树预测所有样本的类别
void testreebag(float x[][MAX_NSAMPLE+1], int nsample, int mdim, int treemap[][MAX_NRNODES+1], int nodestatus[],
                float xbestsplit[], int bestvar[], int nodeclass[], int nrnodes, int ndbigtree, int kpop[],
                int cat[], int jtr[], int nodextr[], int maxcat, int* nbestcat,
                float rpop[], float dgini[], float tgini[], int jin[], float wtx[]){
    int n, kt, m, jcat;
    for (n = 1; n <= nsample; n++) {
        jtr[n] = 0;
        nodextr[n] = 0;
    }
    for (m = 1; m <= mdim; m++) tgini[m] = 0.0f;
    for (int k = 1; k <= nrnodes; k++) {
        rpop[k] = 0.0f;
        kpop[k] = 0;
    }
    for (n = 1; n <= nsample; n++) {
        kt = 1;
        int steps = 0;
        const int max_steps = ndbigtree + 1;
        while (nodestatus[kt] != -1) {
            steps++;
            if (steps > max_steps) {
                jtr[n] = 1;
                nodextr[n] = 1;
                goto label_100;
            }
            if (kt <= 0 || kt > ndbigtree) {
                jtr[n] = 1;
                nodextr[n] = 1;
                goto label_100;
            }
            m = bestvar[kt];
            tgini[m] = tgini[m] + dgini[kt];
            if (cat[m] == 1) {
                if (x[m][n] <= xbestsplit[kt]) {
                    kt = treemap[1][kt];
                } else {
                    kt = treemap[2][kt];
                }
            } else {
                jcat = (int)(x[m][n] + 0.5f);
                if (nbestcat[(jcat-1) * nrnodes + (kt-1)] == 1) {
                    kt = treemap[1][kt];
                } else {
                    kt = treemap[2][kt];
                }
            }
        }
        jtr[n] = nodeclass[kt];
        nodextr[n] = kt;
        if (jin[n] > 0) {
            rpop[kt] = rpop[kt] + jin[n];
            kpop[kt] = kpop[kt] + 1;
        }
    label_100:
        ;
    }
    for (m = 1; m <= mdim; m++) tgini[m] = tgini[m] / nsample;
}

// 预处理邻近度矩阵
void preprox(int near, int nrnodes, int jbt, int nodestatus[], int ncount[], int jb,
             int nod[], int nodextr[], int nodexb[], int jin[], int jinb[],
             int ncn[], int ndbegin[], int kpop[], float rinpop[],
             float rpop[], int npcase[], int nsample){
    int n, ntt, k, nterm, kn;
    for (n = 1; n <= nearvalue; n++) {
        ncount[(n-1) * jbt + (jb-1)] = 0;
        ndbegin[(n-1) * jbt + (jb-1)] = 0;
    }
    ntt = 0;
    for (k = 1; k <= nrnodes; k++) {
        if (nodestatus[k] == -1) {
            ntt = ntt + 1;
            nod[k] = ntt;
        }
    }
    nterm = ntt;
    for (n = 1; n <= nearvalue; n++) {
        rinpop[(n-1) * jbt + (jb-1)] = rpop[nodextr[n]];
        nodexb[(n-1) * jbt + (jb-1)] = nod[nodextr[n]];
        jinb[(n-1) * jbt + (jb-1)] = jin[n];
        k = nodexb[(n-1) * jbt + (jb-1)];
        ncount[(k-1) * jbt + (jb-1)] = ncount[(k-1) * jbt + (jb-1)] + 1;
        ncn[n] = ncount[(k-1) * jbt + (jb-1)];
    }
    ndbegin[(1-1) * jbt + (jb-1)] = 1;
    for (k = 2; k <= nterm + 1; k++) {
        ndbegin[(k-1) * jbt + (jb-1)] = 
            ndbegin[(k-2) * jbt + (jb-1)] + ncount[(k-2) * jbt + (jb-1)];
    }
    for (n = 1; n <= nearvalue; n++) {
        kn = ndbegin[(nodexb[(n-1) * jbt + (jb-1)] - 1) * jbt + (jb-1)] + ncn[n] - 1;
        npcase[(kn-1) * jbt + (jb-1)] = n;
    }
}

// 用决策树预测测试集
void testreelite(float xts[][MAX_NTEST+1], int ntest, int mdim, int treemap[][MAX_NRNODES+1], int nodestatus[],
                 float xbestsplit[], int bestvar[], int nodeclass[], int nrnodes, int ndbigtree,
                 int cat[], int jts[], int maxcat, int* nbestcat, int nodexts[]){
    int n, kt, m, jcat;
    for (n = 1; n <= ntest; n++) {
        kt = 1;
        int steps = 0;
        const int max_steps = ndbigtree + 1;
        while (nodestatus[kt] != -1) {
            steps++;
            if (steps > max_steps) {
                jts[n] = 1;
                nodexts[n] = 1;
                goto label_100;
            }
            if (kt <= 0 || kt > ndbigtree) {
                jts[n] = 1;
                nodexts[n] = 1;
                goto label_100;
            }
            m = bestvar[kt];
            if (cat[m] == 1) {
                if (xts[m][n] <= xbestsplit[kt]) {
                    kt = treemap[1][kt];
                } else {
                    kt = treemap[2][kt];
                }
            } else {
                jcat = (int)(xts[m][n] + 0.5f);
                if (nbestcat[(jcat-1) * nrnodes + (kt-1)] == 1) {
                    kt = treemap[1][kt];
                } else {
                    kt = treemap[2][kt];
                }
            }
        }
        jts[n] = nodeclass[kt];
        nodexts[n] = kt;
    label_100:
        ;
    }
}

// 计算训练集错误率
void comperrtr(float q[][MAX_NSAMPLE+1], int cl[], int nsample, int nclass, float& errtr,
               float tmiss[], int nc[], int jest[], int out[]){
    float cmax, ctemp;
    int n, j, jmax;
    for (j = 1; j <= nclass; j++) tmiss[j] = 0.0f;
    errtr = 0.0f;
    for (n = 1; n <= nsample; n++) {
        cmax = 0.0f;
        if (out[n] > 0) {
            for (j = 1; j <= nclass; j++) {
                ctemp = q[j][n] / out[n];
                if (ctemp > cmax) {
                    jmax = j;
                    cmax = ctemp;
                }
            }
        } else {
            jmax = 1;
        }
        jest[n] = jmax;
        if (jmax != cl[n]) {
            tmiss[cl[n]] = tmiss[cl[n]] + 1.0f;
            errtr = errtr + 1.0f;
        }
    }
    errtr = errtr / nsample;
    for (j = 1; j <= nclass; j++) {
        if (nc[j] > 0) {
            tmiss[j] = tmiss[j] / nc[j];
        } else {
            tmiss[j] = 0.0f;
        }
    }
}

// 计算测试集错误率
void comperrts(float qts[][MAX_NTEST+1], int clts[], int ntest, int nclass, float& errts,
               float tmissts[], int ncts[], int jests[], int labelts){
    float cmax;
    int n, j, jmax;
    for (j = 1; j <= nclass; j++) tmissts[j] = 0.0f;
    errts = 0.0f;
    for (n = 1; n <= ntest; n++) {
        cmax = 0.0f;
        for (j = 1; j <= nclass; j++) {
            if (qts[j][n] > cmax) {
                jmax = j;
                cmax = qts[j][n];
            }
        }
        jests[n] = jmax;
        if (labelts == 1) {
            if (jmax != clts[n]) {
                tmissts[clts[n]] = tmissts[clts[n]] + 1.0f;
                errts = errts + 1.0f;
            }
        }
    }
    if (labelts == 1) {
        errts = errts / ntest;
        for (j = 1; j <= nclass; j++) {
            if (ncts[j] > 0) {
                tmissts[j] = tmissts[j] / ncts[j];
            } else {
                tmissts[j] = 0.0f;
            }
        }
    }
}

// 随机置换 joob
void permobmr(int joob[], int pjoob[], int nout){
    int j, k, jt;
    float rnd;
    for (j = 1; j <= nout; j++) pjoob[j] = joob[j];
    j = nout;
    while (j > 1) {
        rnd = getRandomU();
        k = (int)(j * rnd);
        if (k < j) k = k + 1;
        jt = pjoob[j];
        pjoob[j] = pjoob[k];
        pjoob[k] = jt;
        j = j - 1;
    }
}

// 用决策树预测袋外观测
void testreeimp(float x[][MAX_NSAMPLE+1], int nsample, int mdim, int joob[], int pjoob[], int nout, int mr,
                int treemap[][MAX_NRNODES+1], int nodestatus[], float xbestsplit[], int bestvar[], 
                int nodeclass[], int nrnodes, int ndbigtree, int cat[], 
                int jvr[], int nodexvr[], int maxcat, int* nbestcat){
    int n, kt, m, jcat;
    float xmn;
    permobmr(joob, pjoob, nout);
    for (n = 1; n <= nout; n++) {
        kt = 1;
        int steps = 0;
        const int max_steps = ndbigtree + 1;
        while (nodestatus[kt] != -1) {
            steps++;
            if (steps > max_steps) {
                jvr[n] = 1;
                nodexvr[n] = 1;
                goto label_100;
            }
            if (kt <= 0 || kt > ndbigtree) {
                jvr[n] = 1;
                nodexvr[n] = 1;
                goto label_100;
            }
            m = bestvar[kt];
            if (m == mr) {
                xmn = x[m][pjoob[n]];
            } else {
                xmn = x[m][joob[n]];
            }
            if (cat[m] == 1) {
                if (xmn <= xbestsplit[kt]) {
                    kt = treemap[1][kt];
                } else {
                    kt = treemap[2][kt];
                }
            } else {
                jcat = (int)(xmn + 0.5f);
                if (nbestcat[(jcat-1) * nrnodes + (kt-1)] == 1) {
                    kt = treemap[1][kt];
                } else {
                    kt = treemap[2][kt];
                }
            }
        }
        jvr[n] = nodeclass[kt];
        nodexvr[n] = kt;
    label_100:
        ;
    }
}

// 变量重要性计算
void varimp(float x[][MAX_NSAMPLE+1], int nsample, int mdim, int cl[], int nclass, int jin[], int jtr[], int impn,
            int interact, int msm[], int mdimt, float qimp[], float qimpm[][MAX_MDIM+1], float avimp[], float sqsd[],
            int treemap[][MAX_NRNODES+1], int nodestatus[], float xbestsplit[], int bestvar[], int nodeclass[], int nrnodes,
            int ndbigtree, int cat[], int jvr[], int nodexvr[], int maxcat, int* nbestcat, float tnodewt[],
            int nodextr[], int joob[], int pjoob[], int iv[]){
    int nout, mr, nn, n, jj, k;
    float right, rightimp;
    nout = 0;
    right = 0.0f;
    for (n = 1; n <= nsample; n++) {
        if (jin[n] == 0) {
            if (jtr[n] == cl[n]) {
                right = right + tnodewt[nodextr[n]];
            }
            nout = nout + 1;
            joob[nout] = n;
        }
    }
    if (impn == 1) {
        for (n = 1; n <= nout; n++) {
            nn = joob[n];
            if (jtr[nn] == cl[nn]) {
                qimp[nn] = qimp[nn] + tnodewt[nodextr[nn]] / nout;
            }
        }
    }
    for (k = 1; k <= mdim; k++) iv[k] = 0;
    for (jj = 1; jj <= ndbigtree; jj++) {
        if (nodestatus[jj] != -1) {
            iv[bestvar[jj]] = 1;
        }
    }
    for (k = 1; k <= mdimt; k++) {
        mr = msm[k];
        if (iv[mr] == 1) {
            testreeimp(x, nsample, mdim, joob, pjoob, nout, mr,
                       treemap, nodestatus, xbestsplit, bestvar, nodeclass, nrnodes,
                       ndbigtree, cat, jvr, nodexvr, maxcat, nbestcat);
            rightimp = 0.0f;
            for (n = 1; n <= nout; n++) {
                nn = joob[n];
                if (impn == 1) {
                    if (jvr[n] == cl[nn]) {
                        // qimpm[(nn-1) * mdim + (mr-1)] = 
                        //    qimpm[(nn-1) * mdim + (mr-1)] + tnodewt[nodexvr[n]] / nout;
                        qimpm[nn][mr] = qimpm[nn][mr] + tnodewt[nodexvr[n]] / nout;
                    }
                }
                if (jvr[n] == cl[nn]) {
                    rightimp = rightimp + tnodewt[nodexvr[n]];
                }
            }
            avimp[mr] = avimp[mr] + (right - rightimp) / nout;
            sqsd[mr] = sqsd[mr] + ((right - rightimp) * (right - rightimp)) / (nout * nout);
        } else {
            for (n = 1; n <= nout; n++) {
                nn = joob[n];
                if (impn == 1) {
                    if (jtr[nn] == cl[nn]) {
                        // qimpm[(nn-1) * mdim + (mr-1)] = 
                        //    qimpm[(nn-1) * mdim + (mr-1)] + tnodewt[nodextr[nn]] / nout;
						qimpm[nn][mr] = qimpm[nn][mr] + tnodewt[nodextr[nn]] / nout; // 修改1

                    }
                }
            }
        }
    }
}

// 互补误差函数
float erfcc(float x){
    float t, z;
    z = fabs(x) / 1.41421356f;
    t = 1.0f / (1.0f + 0.5f * z);
    float result = t * exp(-z * z - 1.26551223f + 
                     t * (1.00002368f + 
                     t * (0.37409196f + 
                     t * (0.09678418f + 
                     t * (-0.18628806f + 
                     t * (0.27886807f + 
                     t * (-1.13520398f + 
                     t * (1.48851587f + 
                     t * (-0.82215223f + 
                     t * 0.17087277f)))))))));
    result = result / 2.0f;
    if (x < 0.0f) result = 2.0f - result;
    return result;
}

// 完成变量重要性计算
void finishimp(int mdim, float sqsd[], float avimp[], float signif[], float zscore[],
               int jbt, int mdimt, int msm[]){
    int k, m1;
    float av, se;
    cout << "\n========================================" << endl;
    cout << "Variable Importance Results" << endl;
    cout << "========================================" << endl;
    cout << "Var    Importance    Z-score    Significance" << endl;
    cout << "----------------------------------------" << endl;
    for (k = 1; k <= mdimt; k++) {
        m1 = msm[k];
        avimp[m1] = avimp[m1] / jbt;
        av = avimp[m1];
        se = (sqsd[m1] / jbt) - av * av;
        se = sqrt(se / jbt);
        if (se > 0.0f) {
            zscore[m1] = avimp[m1] / se;
            signif[m1] = erfcc(zscore[m1]);
        } else {
            zscore[m1] = -5.0f;
            signif[m1] = 1.0f;
        }
        cout << fixed << setprecision(4);
        cout << setw(3) << m1 << "    "
             << setw(10) << 100.0f * avimp[m1] << "    "
             << setw(8) << zscore[m1] << "    "
             << setw(8) << signif[m1] << endl;
    }
    cout << "========================================\n" << endl;
}

// 计算双精度向量内积
double dotd(double u[], double v[], int ns){
    double result = 0.0;
    for (int n = 1; n <= ns; n++) result = result + u[n] * v[n];
    return result;
}

// 读取保存的森林并用新数据运行
void testreelite_ptr(float xts[][MAX_NTEST+1], int ntest, int mdim, int* treemap, int nodestatus[],
                     float xbestsplit[], int bestvar[], int nodeclass[], int nrnodes, int ndbigtree,
                     int cat[], int jts[], int maxcat, int* nbestcat, int nodexts[]){
    int n, kt, m, jcat;
    for (n = 1; n <= ntest; n++) {
        kt = 1;
        int steps = 0;
        const int max_steps = ndbigtree + 1;
        while (nodestatus[kt] != -1) {
            steps++;
            if (steps > max_steps) {
                jts[n] = 1;
                nodexts[n] = 1;
                goto label_100;
            }
            if (kt <= 0 || kt > ndbigtree) {
                jts[n] = 1;
                nodexts[n] = 1;
                goto label_100;
            }
            m = bestvar[kt];
            if (cat[m] == 1) {
                if (xts[m][n] <= xbestsplit[kt]) {
                    kt = treemap[(1-1) * nrnodes + (kt-1)];
                } else {
                    kt = treemap[(2-1) * nrnodes + (kt-1)];
                }
            } else {
                jcat = (int)(xts[m][n] + 0.5f);
                if (nbestcat[(jcat-1) * nrnodes + (kt-1)] == 1) {
                    kt = treemap[(1-1) * nrnodes + (kt-1)];
                } else {
                    kt = treemap[(2-1) * nrnodes + (kt-1)];
                }
            }
        }
        jts[n] = nodeclass[kt];
        nodexts[n] = kt;
    label_100:
        ;
    }
}

// 读取保存的森林并用新数据运行
void runforest(int mdim, int ntest, int nclass, int maxcat, int nrnodes,
               int labelts, int jbt, int clts[], float xts[][MAX_NTEST+1], 
               float xbestsplit[], float qts[][MAX_NTEST+1], int* treemap, 
               int* nbestcat, int nodestatus[], int cat[], int nodeclass[], 
               int jts[], int jests[], int bestvar[], float tmissts[], 
               int ncts[], float fill[], int missfill, float code, float& errts, 
               float tnodewt[], float outts[], int idataout, int imax[],
               int look, int lookcls, int nodexts[], int isumout, int* mtab){
    int m, j, n, jb, ndbigtree, idummy;
    ifstream forestFile("savedforest");
    if (!forestFile.is_open()) {
        cerr << "Error: Cannot open savedforest file" << endl;
        return;
    }
    
    // 初始化 qts（每个样本每个类别的累积投票权重）
    for (j = 1; j <= nclass; j++) {
        for (n = 1; n <= ntest; n++) qts[j][n] = 0.0f;
    }
    
    // 读 cat
    for (m = 1; m <= mdim; m++) forestFile >> cat[m];
    
    // 如果 missfill=1，读 fill 并对测试数据填充
    if (missfill == 1) {
        for (m = 1; m <= mdim; m++) forestFile >> fill[m];
        xfill(xts, ntest, mdim, fill, code);
    }
    
    // 统计测试集每个类别的样本数
    if (labelts == 1) {
        for (n = 1; n <= ntest; n++) ncts[clts[n]] = ncts[clts[n]] + 1;
    }
    
    // ============================================================
    // 逐棵树读取并预测
    // ============================================================
    for (jb = 1; jb <= jbt; jb++) {
        forestFile >> ndbigtree;
        for (n = 1; n <= ndbigtree; n++) {
            forestFile >> idummy >> nodestatus[n] >> bestvar[n]
                      >> treemap[(1-1) * nrnodes + (n-1)]
                      >> treemap[(2-1) * nrnodes + (n-1)]
                      >> nodeclass[n]
                      >> xbestsplit[n] >> tnodewt[n];
            for (j = 1; j <= maxcat; j++) {
                forestFile >> nbestcat[(j-1) * nrnodes + (n-1)];
            }
        }
        
        // 用当前树预测测试集
        testreelite_ptr(xts, ntest, mdim, treemap, nodestatus,
                        xbestsplit, bestvar, nodeclass, nrnodes, ndbigtree,
                        cat, jts, maxcat, nbestcat, nodexts);
        
        // 累加投票
        for (n = 1; n <= ntest; n++) {
            qts[jts[n]][n] = qts[jts[n]][n] + tnodewt[nodexts[n]];
        }
        
        // 每 look 棵树输出一次错误率
        if (labelts == 1) {
            if (jb % look == 0 && jb <= jbt) {
                comperrts(qts, clts, ntest, nclass, errts, tmissts, ncts, jests, labelts);
                if (lookcls == 1) {
                    cout << setw(8) << jb;
                    cout << fixed << setprecision(2);
                    cout << setw(10) << 100.0f * errts;
                    for (j = 1; j <= nclass; j++) {
                        cout << setw(10) << 100.0f * tmissts[j];
                    }
                    cout << endl;
                } else {
                    cout << setw(8) << jb;
                    cout << fixed << setprecision(2);
                    cout << setw(10) << 100.0f * errts << endl;
                }
            }
        }
    }
    forestFile.close();
    
    // ============================================================
    // 计算最终预测类别（对每个样本，取累积投票最大的类别）
    // ============================================================
    for (n = 1; n <= ntest; n++) {
        float cmax = -1.0f;
        int jmax = 1;
        for (j = 1; j <= nclass; j++) {
            if (qts[j][n] > cmax) {
                cmax = qts[j][n];
                jmax = j;
            }
        }
        jests[n] = jmax;
    }
    
    // ============================================================
    // 输出每个测试样本的预测详情
    // ============================================================
    {
        ofstream detailFile("predict_detail.txt");
        if (!detailFile.is_open()) {
            cerr << "Error: Cannot create predict_detail.txt" << endl;
        } else {
            // 标题行
            detailFile << "Sample\tTrueClass\tPredClass\tCorrect";
            for (j = 1; j <= nclass; j++) {
                detailFile << "\tVote_" << j;
            }
            detailFile << endl;
            
            // 每个样本一行
            for (n = 1; n <= ntest; n++) {
                detailFile << n << "\t"
                           << clts[n] << "\t"
                           << jests[n] << "\t"
                           << (jests[n] == clts[n] ? "Y" : "N");
                
                for (j = 1; j <= nclass; j++) {
                    detailFile << "\t" << fixed << setprecision(6) 
                               << qts[j][n] / (float)jbt;
                }
                detailFile << endl;
            }
            
            detailFile.close();
            cout << "Prediction details saved to predict_detail.txt" << endl;
        }
    }
    
    // ============================================================
    // 输出错误样本列表
    // ============================================================
    if (labelts == 1) {
        int nerrors = 0;
        cout << "\nMisclassified samples:" << endl;
        cout << "Sample\tTrue\tPred" << endl;
        for (n = 1; n <= ntest; n++) {
            if (jests[n] != clts[n]) {
                cout << n << "\t" << clts[n] << "\t" << jests[n] << endl;
                nerrors++;
            }
        }
        cout << "Total misclassified: " << nerrors << " / " << ntest << endl;
    }
    
    // ============================================================
    // 最终结果与混淆矩阵
    // ============================================================
    if (isumout == 1) {
        if (labelts == 1) {
            cout << "\n========================================" << endl;
            cout << "FINAL RESULTS" << endl;
            cout << "========================================" << endl;
            cout << fixed << setprecision(2);
            cout << "final error test %    " << 100.0f * errts << endl;
            
            // 初始化混淆矩阵
            for (int i = 1; i <= nclass; i++) {
                for (int j = 1; j <= nclass; j++) {
                    mtab[(i-1) * nclass + (j-1)] = 0;
                }
            }
            
            // 填充混淆矩阵
            for (n = 1; n <= ntest; n++) {
                int trueClass = clts[n];
                int predClass = jests[n];
                mtab[(trueClass-1) * nclass + (predClass-1)]++;
            }
            
            cout << "\nTest set confusion matrix:" << endl;
            cout << "            true class" << endl;
            cout << endl;
            cout << "      ";
            for (j = 1; j <= nclass; j++) cout << setw(6) << j;
            cout << endl;
            cout << endl;
            for (int i = 1; i <= nclass; i++) {
                cout << setw(4) << i << "  ";
                for (j = 1; j <= nclass; j++) {
                    cout << setw(6) << mtab[(j-1) * nclass + (i-1)];
                }
                cout << endl;
            }
            cout << endl;
            cout << "========================================\n" << endl;
        }
    }
}

void runforest_old(int mdim, int ntest, int nclass, int maxcat, int nrnodes,
               int labelts, int jbt, int clts[], float xts[][MAX_NTEST+1], 
               float xbestsplit[], float qts[][MAX_NTEST+1], int* treemap, 
               int* nbestcat, int nodestatus[], int cat[], int nodeclass[], 
               int jts[], int jests[], int bestvar[], float tmissts[], 
               int ncts[], float fill[], int missfill, float code, float& errts, 
               float tnodewt[], float outts[], int idataout, int imax[],
               int look, int lookcls, int nodexts[], int isumout, int* mtab){
    int m, j, n, jb, ndbigtree, idummy;
    ifstream forestFile("savedforest");
    if (!forestFile.is_open()) {
        cerr << "Error: Cannot open savedforest file" << endl;
        return;
    }
    for (j = 1; j <= nclass; j++) {
        for (n = 1; n <= ntest; n++) qts[j][n] = 0.0f;
    }
    for (m = 1; m <= mdim; m++) forestFile >> cat[m];
    if (missfill == 1) {
        for (m = 1; m <= mdim; m++) forestFile >> fill[m];
        xfill(xts, ntest, mdim, fill, code);
    }
    if (labelts == 1) {
        for (n = 1; n <= ntest; n++) ncts[clts[n]] = ncts[clts[n]] + 1;
    }
    for (jb = 1; jb <= jbt; jb++) {
        forestFile >> ndbigtree;
        for (n = 1; n <= ndbigtree; n++) {
            forestFile >> idummy >> nodestatus[n] >> bestvar[n]
                      >> treemap[(1-1) * nrnodes + (n-1)]
                      >> treemap[(2-1) * nrnodes + (n-1)]
                      >> nodeclass[n]
                      >> xbestsplit[n] >> tnodewt[n];
            for (j = 1; j <= maxcat; j++) {
                forestFile >> nbestcat[(j-1) * nrnodes + (n-1)];
            }
        }
        testreelite_ptr(xts, ntest, mdim, treemap, nodestatus,
                        xbestsplit, bestvar, nodeclass, nrnodes, ndbigtree,
                        cat, jts, maxcat, nbestcat, nodexts);
        for (n = 1; n <= ntest; n++) {
            qts[jts[n]][n] = qts[jts[n]][n] + tnodewt[nodexts[n]];
        }
        if (labelts == 1) {
            if (jb % look == 0 && jb <= jbt) {
                comperrts(qts, clts, ntest, nclass, errts, tmissts, ncts, jests, labelts);
                if (lookcls == 1) {
                    cout << setw(8) << jb;
                    cout << fixed << setprecision(2);
                    cout << setw(10) << 100.0f * errts;
                    for (j = 1; j <= nclass; j++) {
                        cout << setw(10) << 100.0f * tmissts[j];
                    }
                    cout << endl;
                } else {
                    cout << setw(8) << jb;
                    cout << fixed << setprecision(2);
                    cout << setw(10) << 100.0f * errts << endl;
                }
            }
        }
    }
    forestFile.close();
    if (isumout == 1) {
        if (labelts == 1) {
            cout << "\n========================================" << endl;
            cout << "FINAL RESULTS" << endl;
            cout << "========================================" << endl;
            cout << fixed << setprecision(2);
            cout << "final error test %    " << 100.0f * errts << endl;
            for (int i = 1; i <= nclass; i++) {
                for (int j = 1; j <= nclass; j++) {
                    mtab[(i-1) * nclass + (j-1)] = 0;
                }
            }
            for (n = 1; n <= ntest; n++) {
                int trueClass = clts[n];
                int predClass = jests[n];
                mtab[(trueClass-1) * nclass + (predClass-1)]++;
            }
            cout << "\nTest set confusion matrix:" << endl;
            cout << "            true class" << endl;
            cout << endl;
            cout << "      ";
            for (j = 1; j <= nclass; j++) cout << setw(6) << j;
            cout << endl;
            cout << endl;
            for (int i = 1; i <= nclass; i++) {
                cout << setw(4) << i << "  ";
                for (j = 1; j <= nclass; j++) {
                    cout << setw(6) << mtab[(j-1) * nclass + (i-1)];
                }
                cout << endl;
            }
            cout << endl;
            cout << "========================================\n" << endl;
        }



    }
}
// 将二维实数数组清零的辅助函数（模板版本）
template<int ROWS, int COLS>
void zermr(float (&rx)[ROWS][COLS], int m1, int m2){
    for (int j = 1; j <= m2; j++) {
        for (int i = 1; i <= m1; i++) {
            rx[i][j] = 0.0f;
        }
    }
}

// ============================================================
// 主程序
// ============================================================
int main(int argc, char* argv[]) {
     cout << "Random forest prediction" << endl;
    
    // 1. 读参数文件 savedparams
    ifstream paramFile("savedparams");
    int mdim, ntrain, nclass, maxcat, jbt, nrnodes;
    float code;
    paramFile >> mdim >> ntrain >> nclass >> maxcat >> jbt >> code >> nrnodes;
    paramFile.close();
    
    // 2. 读测试数据
    int ntest_rows, ntest_cols;
    count_columns_and_rows(TEST_FILE, ntest_rows, ntest_cols);
    int ntest = ntest_rows;
    int ntest0 = ntest;
    
    ifstream testFile(TEST_FILE.c_str());
    for (int n = 1; n <= ntest0; n++) {
        for (int m = 1; m <= mdim; m++) testFile >> xts[m][n];
        testFile >> clts[n];
    }
    testFile.close();
    
    // 3. 初始化统计
    zerv(ncts, nclass);
    for (int n = 1; n <= ntest0; n++) ncts[clts[n]]++;
    
    // 4. 调用 runforest
    float errts = 0.0f;
    int isumout = 1;
    int idataout = 0;
    int look = 10;
    int lookcls = 1;
    
    runforest(mdim, ntest, nclass, maxcat, nrnodes,
          /*labelts=*/1, jbt, clts, xts, xbestsplit, qts, 
          (int*)treemap, (int*)nbestcat, nodestatus, cat, nodeclass,
          jts, jests, bestvar, tmissts, ncts, /*fill=*/0, 
          /*missfill=*/0, code, errts, tnodewt, outts,
          idataout, imax, look, lookcls, nodexts, isumout, (int*)mtab);
    
    cout << "Prediction finished, error = " << 100.0f * errts << "%" << endl;
    return 0;
}