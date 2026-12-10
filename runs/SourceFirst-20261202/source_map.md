# GRU官方源码优先：实际调用链及研发输入调整

## 身份与证据层级

正式A0 b4d9ae54eb4143b99a5f6449f3f05260，GSPEC-16 de447b0b0e1f415989dd434e26eaaba1 不变。
从既有a100_frozen_paste.sh解包原probe/anchor（仅源码与指纹，无张量），确认原生路径assert：PyTorch2.10.0a0+b4e4ee81d3.nv25.12、CUDA13.1、cuDNN91700，配置/tmp/gru_a100_five_135o7yej/seeded.yaml SHA f77e7886bfdec1f7bc9497988db99da10d7fc8870a7bf088aef280e334165375；实际GRU类文件SHA d92bdbaceb46d8e7311b3a50abd122ee931b84f8a9f457ffd99afbacd6d57d2c。FIFO131及原层级VJP日志提供实际aten::_cudnn_rnn/_backward与persistent锚点，不以函数名称猜测分派。

本机source git HEAD e05922d09c25376bd9ba56450f8c7b57f641eb88，仅代表当前仓库。逐文件核验：GRU_NPU.py c1493c69…、npu_rnn.py c7ea94b3…均等于冻结950PR守卫；formal.py cb4a1b42…、candidates.py 37137232…匹配GSPEC-16。当前source的pytorch_gru_ts.py b8a5973c…不等于冻结A100 d92bdbac…，不能当作A0实际源码。详细SHA见local_identity.json。

新下载11份官方完整源码，附仓库、ref、路径、URL和文件SHA，见official_manifest.json。GitHub commit API返回403限流，改从官方main/tag原始地址取得：Qlib main快照、PyTorch v2.10.0、Ascend/pytorch v2.10.0；这些ref没有解析到完整commit，已明确resolved_commit=null。公开release不是NVIDIA定制构建，也不是torch-npu2.10.0.post4二进制等价证明。不以最新源替换任何冻结文件。源码许可证随官方源头保留；只用作内部研发参考。

## 完整宿主与设备调用链

原950PR配置/workspace/gru_alignment/GRU-N01_qf3bn2t1/npu.yaml SHA26b44bcb…，加载冻结qlib.contrib.model.GRU_NPU.GRU_NPU。由既有formal/real_steps的实际导入路径及SHA守卫绑定，不凭module文件名推测。完整YAML当前本地未保存，module_path的原始文本不能凭类名补写。

Qlib run/init_instance_by_config → GRU_NPU.__init__（seed、nn.GRU(20,64,2,batch_first)、Linear、Adam）→ fit：dataset.prepare(DK_L)、fillna、ConcatDataset/DataLoader，训练shuffle=True/drop_last=True；验证shuffle=False/drop_last=True。

每轮train_epoch：特征去末列、末时刻label → GRUNPUModel.forward → npu_rnn.rnn_forward双层20步 → fc_out最后时刻 → masked weighted MSE → zero_grad/backward → clip_grad_value_(3.0) → Adam.step。forward/RNG、有效反向、裁剪、优化器应分边界验证，不把fixed-U替代Loss梯度。

fit每轮复用训练loader做test_epoch，再验证loader；train_eval也可能推进采样/RNG，不能随意替换缓存/顺序。以val_score严格改善更新best_param、patience自然早停，再load_state_dict最佳参数并保存。预测使用DK_I、原索引、eval/no_grad及16000/5207分块，返回Series；qrun配置再驱动Qlib信号/组合分析与回测。当前prediction的向量缓存为950PR工程改动，不可自动等价为A0官方预测入口。

A100模型forward：nn.GRU → torch.nn.modules.rnn.GRU.forward → _VF.gru → ATen native/RNN.cpp 的cuDNN可用分派 → native/cudnn/RNN.cpp 的描述符、weight_buf/stride、reserve、_cudnn_rnn，Autograd derivatives.yaml → _cudnn_rnn_backward，先backward_input再backward_weight。该顺序要求在官方源码明确，不再用数值实验猜测。

分解分支：native/RNN.cpp::GRUCell → 两路matmul → _thnn_fused_gru_cell；CUDA RNN.cu明确r/z/n、双偏置位置、5H workspace和backward gate/hx；db由各gate梯度sum(0)。这是ATen CUDA分解cell实现，不等于cuDNN persistent整个训练。NativeAct-V2及已测RNA按各自证据复用，不重开单cell机制研究。

## A—E分类及开发裁决

|对象|类别|已读官方源码/规范|明确内容|真正缺口及是否阻塞|
|---|---|---|---|---|
|完整Qlib组织|A（冻结差异另记）|Qlib GRU::fit/train_epoch/test_epoch/predict，当前NPU冻结类|Loss、值裁剪、Adam调用、自然选模/恢复、采样组织|A0文件commit/必要改动完整绑定仍未齐；不阻塞host修复|
|PyTorch GRU/有效反向|B|rnn.py、RNN.cpp、derivatives.yaml、cudnn/RNN.cpp|参数组织、分派、reserve、有效反向入口和顺序|定制build与公开release差异未齐；不能把cuDNN内部dW写成ATen公式|
|CUDA fused cell|A/C|cuda/RNN.cu + NativeAct历史原生配对|门控/偏置、workspace/反向/db接口|满足的部分直接复用，不再重新开发|
|RNA两侧转换|C/E|NVIDIA PTX规范、已确认GRU原生20/20、成熟位字参考|受测L1转换语义足以保留|不要求恢复cuDNN全部内部细节；本轮不重推RNA|
|cuDNN内部真实归约|D，局部范围|cuDNN9.17 adv API、实际persistent trace、官方RNN接口|布局及接口，未公开内核不作公开实现归属|仅当该归约会改变下一算子设计才做最小补证；不阻塞其他模块|
|host队列/生命周期|A/B|torch-npu OpCommand::RunOpApiV2、OpParamMaker::CopyFunc、NPUStream::stream；冻结post4安装头及官方正确模板|stream(false)不清队列；V2将回调传入EXECUTE_OPAPI_V2，CopyFunc转换入拥有的队列payload；正常sync=false|post4内部具体Copy/Release实现与编译/板验尚待绑定，函数级可验证；CANNBot已具备修复条件|
|成熟MatMul/Adam/clip|E|官方框架调用及历史生产结果|复用成熟实现，不重造|不因微小未知差异新增开发|

NVIDIA公开cuDNN9.17文档匹配探针版本；PTX公开规范可支持指令语义，但目前没有证明实际cuDNN指令序列。CUTLASS kernel名不等于已取得对应调用的完整源码。CUDA13.1归档PTX URL返回404，未将其他版本规范当成冻结13.1实现。

## 本轮直接解决与不再重复

1. 将Qlib宿主控制、ATen分解cell、cuDNN融合整段分开，避免从单cell局部改善推定全模型正确。
2. 通过官方源码确定反向data/weight调用顺序、保存workspace、db接口和队列分派，不再大范围实验反推这些已公开语义。
3. 现有host修复输入已补全源路径、版本层级、实际冻结接口和失败Golden；不因整模型内部未知而延后CANNBot。
4. 当前已由官方CANNBot实际修改host代码c246571a…，RNA device体保持；原CPU104600位字/2 pytest通过/20设备跳过的成绩保留。本轮没有新增算子、设备、精度或性能收益。

## 接下来的唯一主线

继续当前官方host队列/生命周期修复的目标编译和集中回归，既有13文件上传/80秒CPU编译/180秒设备申请仍待批准。规则更新不授予这次导出或设备执行权限。未新增A100申请，不重开RNA/单cell/孤立HF32实验。通过后按完整GRU训练/评估/验证/预测作用域推进，不要求所有中间值逐位一致。

交接：发布GRU-OfficialSourceFirst-RuleAndCallchain-20261202，回执待接收。本轮接收TCN-OfficialSourceFirst-QrunProtocol-20261202。实际复用官方公开源码/成熟组件及既有原生证据，未新增设备。
