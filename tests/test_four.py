import os
import pytest
import json
import torch
from test_default import make_pairs, tiny_flux, train_args, FLUX_CFG, train, load_file


def worker(rank, args, endpoint, world):
    os.environ.update(WORLD_SIZE=str(world), RANK=str(rank), LOCAL_RANK=str(rank))
    torch.set_num_threads(1)
    init = torch.distributed.init_process_group
    def start(backend, **kwargs):
        init("gloo", init_method=endpoint, rank=rank, world_size=world, **kwargs)
    torch.distributed.init_process_group = start
    torch.cuda.is_available = lambda: False
    train.main(args)


@pytest.mark.parametrize("world", [2, 4])
def test_rank_resume(tmp_path, world):
    torch.set_num_threads(1)
    common, data = make_pairs(tmp_path, 3.5, tiny_flux())
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(FLUX_CFG))
    out = tmp_path / "run"
    args = train_args(common, data, out, "v033", cfg, 3.5)
    args += ["--batch_pairs","2","--grad_accum",str(4 // world),"--val_permille","220",
             "--resume_every","1","--keep_every","1"]
    def launch(i):
        torch.multiprocessing.spawn(worker, (args,(tmp_path / f"init{i}").as_uri(),world), nprocs=world)
    launch(1)
    folder = out / "v033"
    def weights():
        return load_file(str(folder / "checkpoint-4/pytorch_lora_weights.safetensors"))
    original = weights()
    assert json.loads((out / "log.jsonl").read_text().splitlines()[-1])["pairs_seen"] == 28
    for tag in ("final","checkpoint-4","checkpoint-3","checkpoint-2"):
        (folder / tag).rename(tmp_path / tag)
    launch(2)
    resumed = weights()
    for key in original:
        torch.testing.assert_close(original[key], resumed[key], atol=0, rtol=0)
