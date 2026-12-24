# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest
import torch

from vllm.model_executor.model_loader.weight_utils import np_cache_weights_iterator


def _iterate(hf_folder: str, state: dict[str, torch.Tensor]):
    bin_file = os.path.join(hf_folder, "pytorch_model.bin")
    torch.save(state, bin_file)
    return dict(
        np_cache_weights_iterator(
            model_name_or_path=hf_folder,
            cache_dir=None,
            hf_folder=hf_folder,
            hf_weights_files=[bin_file],
            use_tqdm_on_load=False,
        )
    )


def test_np_cache_round_trip(tmp_path):
    state = {"model.embed.weight": torch.arange(4.0), "lm_head.bias": torch.ones(2)}
    hf_folder = str(tmp_path)
    for _ in range(2):  # dump the cache, then read it back
        weights = _iterate(hf_folder, state)
        assert weights.keys() == state.keys()
        for name, tensor in state.items():
            torch.testing.assert_close(weights[name], tensor)


@pytest.mark.parametrize("name", ["{root}/escaped.npy", "../escaped.npy", "a/b"])
def test_np_cache_rejects_names_outside_cache_dir(tmp_path, name):
    """A checkpoint's tensor names must not choose where npcache writes."""
    hf_folder = tmp_path / "model"
    hf_folder.mkdir()
    name = name.format(root=tmp_path)
    with pytest.raises(ValueError, match="not a valid npcache file name"):
        _iterate(str(hf_folder), {name: torch.ones(2)})
    assert not (tmp_path / "escaped.npy").exists()
    assert not (hf_folder / "escaped.npy").exists()
