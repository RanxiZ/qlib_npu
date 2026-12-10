# Actual production-source→Golden frontier map

OfficialNumerical completed local read/parse; no device/newnumericrun. MainR0 fullbusinessfailure retained.

## Source prod
/Users/zranxi/Projects/qlib-npu/z30084427/gru_phase2/source/qlib/contrib/model/GRU_NPU.py
SHA c1493c69421f8ff71c1df706969b4b050675a6dc0e824fa3a72ff74f61531594;version frozen950PR c1493c69 sourceHEAD e05922d0
Functions/lines {"def train_epoch": [188], "def test_epoch": [212], "best_param =": [300], "load_state_dict(best_param)": [308], "torch.save(best_param": [309], "def predict": [315], "def forward": [355]}

## Source rnn
/Users/zranxi/Projects/qlib-npu/z30084427/gru_phase2/source/qlib/contrib/model/npu_rnn.py
SHA c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb;version frozen950PR c7ea94b3
Functions/lines {"def gru_layer_forward": [11], "def rnn_forward": [64], "F.linear": [23, 28, 47, 53], "torch.sigmoid": [29, 30, 54, 55, 57], "torch.tanh": [31, 56, 59]}

## Source vjp
/Users/zranxi/Projects/qlib-npu/z30084427/gru_phase2/runs/GRU-FullCompatibility-V1/integration/effective_vjp.py
SHA 14e928a220c575801620619d219f145b73c0fcf19cff0f4ce10d66b8a80a284e;version frozen effective14e928a2
Functions/lines {"def time_major": [8], "class _GateTap": [12], "class _WeightVJP": [22], "def backward": [18, 35], "def run_layer": [45], "history.append": [67], "wi_fixed": [57, 61], "torch.cat": [41], "ctx.compute": [26, 42]}

## Source candidate
/Users/zranxi/Projects/qlib-npu/z30084427/gru_phase2/runs/GRU-FullCompatibility-V1/integration/candidate.py
SHA 0d6f94f1ddc2cb3a260557f25137eb588aa7fd7c842a9eb38830a03b57123c7f;version frozen0d6f94f1
Functions/lines {"def weight_gradient": [12], "def __call__": [18], "wi.shape": [19], "recurrent_hf32=False": [24]}

## Source cell
/Users/zranxi/Projects/qlib-npu/z30084427/gru_phase2/runs/AlignedGRUCell/cannbot_native/native_act_v2/native_bias/cell.py
SHA 988ad709e371085b118ecdee8a02f4a670c4e2722d23a34f066f5813515cf28d;version historical localNativeAct wrapper; actualtargetsha comparison explicitlyrecorded below
Functions/lines {"def forward": [35, 70], "def backward": [51, 77], "saved =": [46, 71], "groups =": [58, 62], "return di": [60, 65], "launch_bias_sum": [21, 22, 64], "def _launch": [26]}

## Source cuda
/Users/zranxi/Projects/qlib-npu/z30084427/gru_phase2/runs/SourceFirst-20261202/official/pytorch_release/aten/src/ATen/native/cuda/RNN.cu
SHA 419ab674ee599d2d06911e917573795521eabfcc96585aaed5adc03e7dcc312f;version official PyTorchv2.10.0 snapshot; not NVIDIA nv25.12 binaryequivalence
Functions/lines {"void gru_cell_forward": [252], "void gru_cell_backward": [322], "rg = sigmoid": [302], "accscalar_t gig": [228, 345], "grad_input_gates.sum": [662], "grad_hidden_gates.sum": [663]}

## Source aten
/Users/zranxi/Projects/qlib-npu/z30084427/gru_phase2/runs/SourceFirst-20261202/official/pytorch_release/aten/src/ATen/native/RNN.cpp
SHA 52c89ddb9ebc5410a8e9805e6e5c2ecce2aaf6a0f0820246b150b2a61bac5d71;version official PyTorchv2.10.0 snapshot
Functions/lines {"struct GRUCell": [766], "matmul_ih": [158, 196, 275, 414, 498, 554, 555, 740, 776], "matmul_hh": [159, 199, 278, 417, 501, 557, 558, 741, 777], "_thnn_fused_gru_cell": [30, 778]}

## Source cudnn
/Users/zranxi/Projects/qlib-npu/z30084427/gru_phase2/runs/SourceFirst-20261202/official/pytorch_release/aten/src/ATen/native/cudnn/RNN.cpp
SHA 1c2e193c9ae449ed69d4837406ff6eb497ff528ef322ba436cb7bee333e42404;version officialv2.10.0; cuDNNprivate kernelnotpublic
Functions/lines {"_cudnn_rnn_backward": [23, 72, 96, 1739, 1967, 1969, 2156, 2157, 2158, 2209, 2232], "_cudnn_rnn_backward_input": [1739, 1967, 2157, 2209], "_cudnn_rnn_backward_weight": [1969, 2156, 2232]}

## Source qrun
/Users/zranxi/Projects/qlib-npu/z30084427/gru_phase2/runs/GRU-FullCompatibility-V1/qrun_request/run.py
SHA 66a5b3486a5ea8a2e6d262ea8e3b96893fcdb595ced06a29c1245a145605b2df;version actualdeployedP04 66a5b348
Functions/lines {"phase == 'train'": [89], "def evaluate": [121], "def prediction": [134], "candidate.dw_calls.clear": [108, 114, 118], "def projection": [79], "load_frozen_model": [46]}

## L0_gate_true_adjoint
Production prod:train_epoch;candidate:__call__ L0branch;cell:AlignedGRUCell.forward/backward;cuda:gru_cell_forward/backward; 800x20x20 input;800x64hidden;800x192projectedgates;5Hsavedworkspace
ActualGolden keys ['tensors.d.weight_ih_l0', 'tensors.d.bias_ih_l0', 'tensors.d.bias_hh_l0', 'real_pair.dX', 'real_pair.dH0']
Consumed: A100native/split sequence,dX,dH0,bothlayerbiases exact; L0dWI RMS1.606244765334666e-5/3839unequal despite sameexternalfixedU. NativeinternalL0sequence notdirectlyobserved (split_l0_scope.native_l0_directly_observed=false).
Missingedge: ActualnativeL0 pertimeprojectedgate savedworkspace andrealLoss adjoints notarchived; cannot equate internalgateadjoints from finaldX equality. Currentmodel rawL0grad only4A100fixedUcoords, not matchedrealLossupstream.
Designimpact: Do not redesigngate/bias just from finalbusiness. ExistingexternalfixedU establishesnativevsdecompositionboundary; next mechanismdesign must separate gate-gradient numericalproduction from matmul/reduction. Exactmathreference below sufficient for math/spec input; no need newCPUmechanismsearch.

## L1_BPTT_RNA
Production vjp:time_major;vjp:_GateTap.backward;vjp:_WeightVJP.backward;vjp:run_layer; source16000x64/gate16000x192→192x64;inputwhole-sequence time-major vs recurrent20cat
ActualGolden keys ['FIFO147.results.paired_real_dw[step1,2][input,recurrent]', 'real_pair.d.weight_ih_l1', 'real_pair.d.weight_hh_l1', 'controlled_dw.rows']
Consumed: ActualfourwholeRNAoutputs error0 andstep250stateSHA bridge; source/gateactualhashesparsed. Nativevs splitL1dWI RMS8.449820904991168e-6,dWH1.9537998157064307e-6, whileexternaldX/dH0exact. controlledrows nativeRNA roundingwitness consumed, not rederive.
Missingedge: No perproductionA100realLoss matchedsource/gate/partitionaccumulation; fourpointnativefullmodelnotfulloperandGolden.
Designimpact: KeepRNAcomponent/soleedge; do not recompile/replicate20tests orreinventconversion. BPTTandmatmulaggregationremainpossiblefrontier onlyif matchedlocaledgefails, not establishedbusinesscause.

## train_eval_bridge
Production qrun:layer;qrun:projection;qrun:evaluate;qrun:prediction;prod:test_epoch;prod:predict;rnn:gru_layer_forward; training800x20;predictionchunks16000/5207;2layershidden64
ActualGolden keys ['scalar.prediction', 'qrun_result.trajectory', 'archive_cpu_receipt.score_diff/ranking/report', 'positions_cpu_receipt']
Consumed: Actualphasecode candidateonlytrain,originalDoutside;actualbest15/best4;score261178unequalof261207,RMS1.7904616322180137e-5;rank839days,holdingsets51days.
Missingedge: No sameactualtrainedbestweight candidate-vs-D pairedforward collection; outputscomparedcurrentlydifferentindependentlytrainedweights.
Designimpact: Cannot attributephaseincompatibilityfrom these outputdeltas. KeepGSPECpredictionunchanged; no forcedunification/no datespecialcases. Any fixedweightinference diagnostic needsappropriateofficialinferencecapabilitycheck andnewdeviceauthorization; this sourcefactalone notrequire rewrite.

## best_restore_business
Production prod:fit best_param deepcopy;prod:load_state_dict/torch.save;prod:GRUNPUModel.forward;prod:predict; 10parameter groups→laststepLinear→261207scores871days
ActualGolden keys ['scalar.artifacts.params.pkl', 'scalar.artifacts.pred.pkl', 'scalar.artifacts.portfolio_analysis/positions_normal_1day.pkl', 'scalar.metrics']
Consumed: Naturalbest4 restore/sourcepath present andindependentrecorder paramsSHA97b80c...,predSHAdd7c...;actualCPUholdings/report differencesconfirmed withoutNPUparamload.
Missingedge: A100sameidentitybestweighttensor values/fullpred/orderintents notavailable locally; fileSHAs proveprovenancenot numericalstateequality.
Designimpact: Do not substituteA100checkpoint orpromotecombo. Validatedscalar/rank/holdingschain exists; no need redoqrun toprovebusinessregression. Next repairneedsearliesttrainingnumericaledge not retrospective metricfitting.

Completeactual4pointindices/values,directions,identitySHA,native/splitperTensorstats,controlledRNAwitnessrowsandFIFO147fullpairsare materialized in golden_frontier_map.json, not just pathstubs.

## Production NativeAct source identity correction
Local native_bias/cell.py SHA988ad709 is historical, not actual targetimportSHA294add417 from FIFO143CPUreceipt. Exhaustive localcell.py SHA scanfoundnomatch. Do not equate itsHost/backwardbodywithcurrentproduction. Exactactualsourcepath /workspace/gru_alignment/native_bias.cILeeL/share_native_act_v2.Q4bNbi/cell.py andmanifest produceravailable; requires only readonly textsource/provenance export before currentgate implementationreview, no device. Otherfrozenproductioneffective/candidate/model sources are bound. Goldenmathreference preparedfromactualofficial CUDA source,ASTPASS notexecuted,notcuDNNnative.

## Actual source gap resolved this round
Puretexttargetcell294add417/manifest73f039b5 exportedandasserted;source_evidence preservesactualbytes. All8nonbinarymanifestdependencies matchalreadyavailablelocalexactSHA,includingaligned_gru.asc9bd1b935,bias_sum.ha36e8961. Currentcellusesrun_path activationtables (historicalwrapperimportline differs),sameKernel/library names. AlignedGRUCell preserves5Hsaved andbackwardreturn,shape800groups1 selects explicit4lane FP32bias_partial;productionkernel dN usesfmaf(-n,n,1),not genericreference separateexpression bitsequence. This concrete producer→mathreference→nativewitness map is completed, not futurework. Sourceidentitygap CLOSED, trueA100realLossgateadjoint/accumulationgap remains precise.
ActualNativeActctypes launch receives stream.npu_stream;RNAHostfix usesdifferentAPI. Rawlaunch alone cannot prove identicalqueuefault withoutfrozenstreamproperty contract. No unjustifiedCANNBotnewpatch/boardtest.

## ExactNativeAct current_stream contract frontier
OfficialNPUStream.cppv2.10.0SHA recordedinJSON: L417-444noargstream() conditionallyMakeSureQueueEmpty;L838-847falseoverloadbypasses/truecallnoarg. CurrentNativeActPythoncurrent_stream→Streamconstruction→npu_streamcachedhandlebinding mustbecheckedtogether;rawctypesnotproofqueuefault. Frozenpost4Python/C++getter/constructormapping is the onlypreciseHostcontractmissingedgehere,notallNativeActmath. No newdevice authorizedornecessaryforthissourcecheck.

## Actualpost4commit discovered
Installedversion.py git_version5dd8ef3f9b375b5ae4a83538d5785754148c3302,not publicv2.10tagguess. Actualstreams.pySHA241741... inherits_C._NPUStreamBase andsuperconstruct;headerSHA4d0b32... declares bothstream()andstream(bool);Stream.cppnotinstalled. ExactcommitofficialsourceURLs handedforreadonlyretrieval toclose binding,notnewdevice.

## Exact frozenpost4NativeActstream contract consumed
Installedversiongit5dd8ef3f9b375b5ae4a83538d5785754148c3302 yieldedHTTP200officialStream.cpp/NPUStream.cpp/__init__,allURL/date/SHAsin source_evidence/fetch_receipt. Stream.cppL91-95 getterTHNPStream_get_npu_streamcalls self->npu_stream.stream() withoutfalseargument;L158registersproperty,constructorL16-70storesNPUStreamobject. NPUStream.cppL417-445 ordinarynonexternal/nonSyncLaunchinitializedqueue callsMakeSureQueueEmpty;externalstream earlyreturnsrawhandle. Thus NativeActcurrent_stream(...).npu_stream prelaunch path has materiallydifferentqueue-readinesscontract fromoldRNAstream(false). Cannotdeclare identicalHostqueuefault orblindlycopyitsrepair. Queueflushforreadiness is not globaldevicecompletion;Tensorlifetime/currentstream ownership stillinterpretedbyscope. No supportednewNativeActnumericfailure,so no Hostpatch/newboard justified byrawctypes alone. __init__L158-165 reexportscurrent_streamfromutils;exactutilsbodymaycompletealiasidentitybutdoesnotundoactualgetternoparamqueuebehavior.

## Current_stream chain fully resolved (exact5dd8commit)
utils.py260-273current_stream lazyinit→_C._npu_getCurrentStream→Stream(stream_id,device_index,device_type);installedstreams.py24-26→_Cbaseconstructor;Stream.cpp16-70unpack3constructsNPUStream;descriptor158→getter91-95→noargstream();NPUStream.cpp417-445ordinaryqueue-readinessMakeSureQueueEmpty. This closes lastsourcebindingedge. It is notRNAfalsebypass;noHostpatchornewboardexperiment justified. Externalstreamearlyreturn/sync-launchconditionalpaths distinct,not claimall schedules.
NativeActmanifestexplicitlyscopeaten-gru-cell-fp32-h64;actuala100_hashes.json7outputs×3shapes mapsy/workspace/di/dg/dh/dbIH/dbHH via bias_check.py27. This supportsreuseunderthatcontrolledATenGolden,notcuDNNpersistentwhole20steptrueLossnumeric equivalence. Actualnative-vs-splitGolden shows all4dW change evenwhen dataadjoints/bias/forwardexact, so source/a100Golden distinction changesdesign directly: don't optimizewrong referenceorblindlyredevelop RNA.
