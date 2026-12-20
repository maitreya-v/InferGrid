import unittest

from scripts.gpu_test import check_transfer, gpu_pods, transfer_metrics


class GPUChecks(unittest.TestCase):
    def test_positive_transfer_delta_required(self):
        text = """# HELP vllm:nixl_bytes_transferred_sum total
vllm:nixl_bytes_transferred_sum{model_name="Small Model"} 1.024e3
vllm:nixl_xfer_time_seconds_count{engine="0"} 1
vllm:nixl_num_failed_transfers_total{engine="0"} 0
"""
        empty = transfer_metrics("")
        after = transfer_metrics(text)
        self.assertEqual(check_transfer(empty, after), dict(transfers=1, bytes=1024, failures=0))
        for invalid in [empty, dict(after, failures=1), dict(after, bytes=0)]:
            with self.assertRaises(RuntimeError):
                check_transfer(empty, invalid)
        with self.assertRaises(RuntimeError):
            check_transfer(after, after)

    def test_only_ready_gpu_pods_count(self):
        pod = dict(metadata=dict(name="worker"), spec=dict(containers=[{}]),
                   status=dict(podIP="10.0.0.1", conditions=[]))
        data = dict(items=[pod])
        self.assertFalse(gpu_pods(data))
        pod["status"]["conditions"].append(dict(type="Ready", status="True"))
        with self.assertRaises(RuntimeError):
            gpu_pods(data)
        pod["spec"]["containers"][0]["resources"] = dict(limits={"nvidia.com/gpu": "1"})
        self.assertEqual(gpu_pods(data), {"10.0.0.1:8000":"worker"})
