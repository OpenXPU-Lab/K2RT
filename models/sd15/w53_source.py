"""Connect the pinned W53 SDK registrations to host image admission."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil

if __package__:
    from .import_sources import replace_once
else:
    from import_sources import replace_once


HEADERS = {
    "resident.h": ("ResidentSoftmax", "resident", "bcefcbf3b5fbb7610b04188f814dfa67b55433f51e74bf5fc8c74a2e365f7af8"),
    "reverse.h": ("ReverseQK", "reverse", "c54d8ae245399d432883450186b499f97d540bf0417c66627cfbcd79641a6fe7"),
    "fullpv.h": ("FullPV", "full", "56a6a8c61735cd8bf549a29f7a8d163edacb3c59e1486d9511c26231c845d5d5"),
    "crosspv.h": ("CrossPV", "cross", "bc7179fd80341c0aff7ad3f3d8c2272cec79b79e01212d79da1ebda10349107e"),
    "geglu.h": ("DeviceGEGLU", "geglu", "7ea74210cfc8629b23f26402855a28018f3320f6395303b15db1240bdb3462ee"),
}
TRAJECTORY = {
    "8515731912cc9427a51ff71d94a2ed7445aa3aec66f53537319d86f25c211044",
    "4fdaa6504f0c5bef275f85be9232b29fd8928222544aac909497731d764aab17",
}


def pinned(file, accepted):
    data = file.read_bytes()
    if sha256(data).hexdigest() not in accepted:
        raise ValueError("unknown W53 source " + file.name)
    return data.decode("ascii")


def bind_header(text, class_name):
    text = replace_once(text, "#pragma once", '#pragma once\n#include "w53_images.h"')
    brace = " {" if class_name in ("ResidentSoftmax", "DeviceGEGLU") else "{"
    text = replace_once(text, f"    {class_name}(){brace}",
                        f"    explicit {class_name}(const w53::Payload& admitted){brace}")
    at = text.index("        const char* ")
    end = text.index("\n", text.index("        bytes.resize(", at))
    text = text[:at] + "        const auto& bytes=admitted.upload;\n        symbol=admitted.entry;" + text[end:]
    if text.count("xpu_create_sd_func(") != 1 or 'std::getenv("SD15_' in text:
        raise ValueError("unexpected W53 binding sites " + class_name)
    return text


def trajectory(text):
    text = replace_once(text, '    check(xpu_set_device(0),"device");', '''
    const HashLibrary image_hash;
    const auto admitted=w53::check_request(image_hash.sha);
    check(xpu_set_device(0),"device");
    int image_pd=-1;
    uint64_t image_pci=0,image_model=0;
    check(xpu_current_device(&image_pd),"W53 domain");
    if(image_pd!=0)throw std::runtime_error("W53 requires PD0");
    check(xpu_device_get_attr(&image_pci,XPUATTR_PCI_ADDRESS,image_pd),"W53 PCI");
    check(xpu_device_get_attr(&image_model,XPUATTR_MODEL,image_pd),"W53 model");
    if(image_pci!=0x100||image_model!=0)throw std::runtime_error("W53 device identity");'''.lstrip("\n"))
    for name, role, _ in HEADERS.values():
        text = replace_once(text, f"std::make_unique<{name}>()",
                            f"std::make_unique<{name}>(w53::get(admitted,w53::Image::{role}))")
    return text


def generate(tree, out):
    unet = tree / "unet"
    patched = {file: bind_header(pinned(unet / file, {sha}), cls)
               for file, (cls, _, sha) in HEADERS.items()}
    patched["trajectory.cpp"] = trajectory(pinned(unet / "trajectory.cpp", TRAJECTORY))
    shutil.copytree(tree, out)
    for file, data in patched.items():
        (out / "unet" / file).write_bytes(data.encode("ascii"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    generate(args.source, args.destination)
