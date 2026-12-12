from contextlib import nullcontext
import json
import unittest
from acceptance import drive,verify_observation,RETIRED

class Session:
    def __init__(self):
        self.images=["1"*64];self.calls=[];self.held=False;self.permitted=True;self.admit=True;self.oracle=True
    def exclusive_window(self,stage):return nullcontext(self)
    def explicitly_authorized(self,stage):return self.permitted
    def hold_released(self):return self.permitted
    def identity_checked(self):return True
    def predecessor_passed(self,stage):return stage=="B"
    def resolve_images(self,op):return self.images
    def admitted(self,op,images):return self.admit
    def matches_capture(self,op,observed):return observed["fake_window"]==432
    def perform_and_capture(self,op,images):
        self.calls.append(op)
        # Synthetic records exercise validation without ever loading a provider.
        return json.dumps(dict(operation=op,status="pass",cleanup_proved=True,provider="physical",healthy_after=True,
                               implicit_cpu_ops=0,device_errors=0,physical_submissions=len(self.calls)-1,
                               fake_window=432,loaded_image_sha256=list(images),
                               upload_readback_equal=True,oracle_pass=self.oracle,guards_ok=True)).encode()
    def commit_stage(self,stage,evidence):return len(evidence)
    def hold_and_drain(self):self.held=True

class Acceptance(unittest.TestCase):
    def test_gemv_counts_and_shared_clock(self):
        op="resident-int8-gemv-pipeline"
        record=dict(operation=op,status="pass",cleanup_proved=True,provider="physical",healthy_after=True,
                    device_errors=0,implicit_cpu_ops=0,physical_submissions=2,oracle_pass=True,guards_ok=True,
                    common_wall_ns=12345,host_transfer_bytes=0,shape=[1,16384,4096],dtype="i8*i8->i32",
                    iterations=2,variant="split",timer_scope="first-submit-through-last-completion",
                    data_input_bytes=2*(67108864+4096),data_output_bytes=2*65536,macs=2*67108864)
        verify_observation(op,record)
        for key,value in (("shape",[1,4096,16384]),("data_input_bytes",2*(67108864+65536)),
                          ("timer_scope","sum-of-PD-times"),("macs",4*67108864),("iterations",True)):
            with self.subTest(key=key),self.assertRaises(ValueError):verify_observation(op,dict(record,**{key:value}))

    def test_controls(self):
        good=Session();self.assertEqual(drive("C",good),2)
        for attr,value in (("images",[]),("images",[RETIRED]),("images",["bad"]),("admit",False),("permitted",False),("oracle",False)):
            s=Session();setattr(s,attr,value)
            with self.assertRaises(ValueError):drive("C",s)
            self.assertEqual(len(s.calls),2 if attr=="oracle" else 0)
            if attr!="permitted":self.assertTrue(s.held)
        with self.assertRaises(ValueError):drive("F",Session())

if __name__=="__main__":unittest.main()
