import importlib.util,pathlib,unittest
p=pathlib.Path(__file__).parent
spec=importlib.util.spec_from_file_location("observer",p/"normal_loss_observer.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class LocalContract(unittest.TestCase):
 def test_missing_identity_rejected_before_model(self):
  with self.assertRaises(ValueError):m.collect_normal(None,None,None,None,None,identity={})
 def test_fresh_grad_rejected_before_forward(self):
  class P:grad=object()
  class N:
   def parameters(self):return [P()]
  with self.assertRaises(ValueError):m.collect_normal(N(),None,None,None,None,identity={k:"actual-required" for k in ("run_id","model_source_sha256","checkpoint_tensor_manifest","input_manifest","loss_source_sha256","runtime_manifest","mode")})
 def test_wrong_parameter_count_rejected(self):
  class N:
   def parameters(self):return []
   def named_parameters(self):return []
  with self.assertRaises(ValueError):m.collect_normal(N(),None,None,None,None,identity={k:"actual-required" for k in ("run_id","model_source_sha256","checkpoint_tensor_manifest","input_manifest","loss_source_sha256","runtime_manifest","mode")})
if __name__=="__main__":unittest.main()
