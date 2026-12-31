"""Exercise report publication without a CUDA device."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import burst_benchmark


class Reports(unittest.TestCase):
    def test_failed_rerun_preserves_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            args = ['benchmark', '--binary', __file__, '--output', tmp, '--presentation', 'offscreen',
                    '--particles', '5', '9', '--samples', '2']
            total, width, samples = '3', '320', '0,2\n1,1\n'

            def simulate(command, **kwargs):
                config = json.loads(Path(command[-1]).read_text())
                burst = config['application']['burst_benchmark']
                count = burst['particles']
                csv = Path(burst['output'])
                csv.write_text('particles,frames,total_ms,mean_ms,framebuffer_width,framebuffer_height\n'
                               f'{count},2,{total if count == 9 else 3},1.5,{width},240\n')
                Path(str(csv) + '.frames.csv').write_text('sample,post_tick_ms\n' + samples)
                Path(config['captures'][0]['path']).write_text(str(burst['speed']))

            def files():
                return {p.name: p.read_bytes() for p in output.iterdir() if p.suffix != '.log'}

            with patch('sys.argv', args), patch('subprocess.run', simulate):
                burst_benchmark.main()
                original = files()
                config = json.loads(original['5.json'])
                self.assertEqual(config['captures'][0]['path'], str(output / '5.ppm'))
                self.assertEqual(config['application']['burst_benchmark']['output'], str(output / '5.csv'))
                args.extend(['--speed', '90'])
                for total, width, samples in [('nan', '320', '0,2\n1,1\n'), ('3', '0', '0,2\n1,1\n'),
                                              ('3', '320', '0,2\n0,1\n'), ('3', '320', '0,inf\n1,1\n'),
                                              ('3', '320', '0,2\n1,-1\n')]:
                    with self.assertRaises(ValueError):
                        burst_benchmark.main()
                    self.assertEqual(files(), original)


if __name__ == '__main__':
    unittest.main()
