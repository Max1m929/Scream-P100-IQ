import os,sys,unittest
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run
class Guards(unittest.TestCase):
    def test_sensors(self):
        for t,w,m,ok in [(40,125,16000,True),(70,125,16000,False),(40,150,16000,False),(40,125,1200,False),(float("nan"),125,16000,False)]:
            s="A,Tesla P100-PCIE-16GB,39,125,16000\nB,Tesla P100-PCIE-16GB,%s,%s,%s"%(t,w,m)
            with patch.object(run.sp,'check_output',return_value=s):
                if ok:run.cards('A,B',True)
                else:
                    with self.assertRaises(RuntimeError):run.cards('A,B',True)
    def test_bad_file(self):
        with self.assertRaises(SystemExit):run.verify(Path(__file__),'0'*64)
    def test_profile(self):
        for mode,ctx in [('fast','65536'),('precision','131072'),('long','196608')]:
            with patch.object(sys,'argv',['run.py',mode,'test.gguf']),patch.dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-A,GPU-B',IQ_API_KEY='x'*32,M5N_READ_POWER='185'),patch.object(run,'verify'),patch.object(run,'cards'),patch.object(run.sp,'Popen',side_effect=InterruptedError) as proc:
                with self.assertRaises(InterruptedError):run.main()
                argv=proc.call_args.args[0];env=proc.call_args.kwargs['env']
                self.assertEqual(argv[argv.index('-c')+1],ctx)
                self.assertEqual(env['IQ_LONG_K'],str(int(mode!='fast')))
                self.assertEqual(env['M5N_IQ_DOWN_COAL'],env['IQ_LONG_K'])
                self.assertIn('m5n-'+mode,argv[argv.index('--engine')+1])
                self.assertNotIn('M5N_READ_POWER',env)
                self.assertEqual(env['M5N_XCHG'],'host')
                self.assertEqual(env['IQ_RC4_DIAG'],'1')
                self.assertEqual(env['M5N_CACHE_META'],'1')
if __name__=='__main__':unittest.main()
