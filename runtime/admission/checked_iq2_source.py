"""Derive the M1 IQ2 loader from the frozen single-block host source."""
import argparse
from pathlib import Path

from image_review import SRC, catalog, digest, iq2_header, need, read_files, review_bytes


SINGLE = "baeef79be11784c3132d266bc7acff3c725de4a404df10187270b0389a12166e"


def checked_source(source):
    need(digest(source) == SINGLE, "unrecognized IQ2 loader source")
    src = source.decode("ascii")

    def replace(before, after):
        nonlocal src
        need(src.count(before) == 1, "unrecognized IQ2 loader binding site")
        src = src.replace(before, after)

    replace('#include <sys/stat.h>',
            '#include <sys/stat.h>\n#include "image_admission.h"\n#include "iq2_image_policy.h"')
    replace('    const char *entry;', '    const char *entry;\n    struct image_route image;')
    start = src.index('    return load(dir,"iq2.bin"')
    end = src.index('\n}', start)
    src = src[:start] + '''    if (!load(dir,"iq2.bin",data[0]+G,raw,iq2_image_policy.payload_sha) ||
        !load(dir,"request.bin",data[1]+G,X,"77e84b78019745b4c1a4ae083ba1fc6f273f88f1bb42bcac10a2a215d818f1e9") ||
        !load(dir,"arena.bin",data[2]+G,W,"a6445ab88a29d3f1efe76eda72bfacd1aff1ff853e2d19214403040295909a1e") ||
        !load(dir,"result.bin",gold,Y,"587c0ae725d00df821bded6f7bd8e968ed5cb7b42f4703615975b861dc83a830"))
        return 0;
    uint32_t tiles=0;
    memcpy(&tiles,data[1]+G,sizeof(tiles));
    if (tiles!=1) return 0;
    j.image=(struct image_route){
        .origin=IMAGE_EXTERNAL,.entry=j.entry,.phase="decode",.stage=0,.pd=0,.pci=0x100,
        .rows=1,.k=512,.m=32*tiles,.experts=8,.clusters=4,.cores=16,.words=6,.pc=0
    };
    return image_admits(&iq2_image_policy,&j.image,j.execute?IMAGE_DISPATCH:IMAGE_BIND_ONLY,
                        data[0]+G,raw,j.len[0]-2*G);''' + src[end:]
    replace('    int rc=xpu_launch_config(4,16,(XPUStream)(uintptr_t)j.sdk.stream);',
            '''    if (stage!=j.image.stage || !image_route_matches(&iq2_image_policy,&j.image,IMAGE_DISPATCH))
        return K2RT_INVALID;
    int rc=xpu_launch_config(j.image.clusters,j.image.cores,(XPUStream)(uintptr_t)j.sdk.stream);''')
    replace('    TRY(xpu_create_cl_func(&j.fn,j.ptr[0],j.len[0]-2*G,0,6,0,j.entry,true));',
            '''    j.image.pd=j.sdk.pd;
    if (!image_route_matches(&iq2_image_policy,&j.image,j.execute?IMAGE_DISPATCH:IMAGE_BIND_ONLY))
        return K2RT_INVALID;
    TRY(xpu_create_cl_func(&j.fn,j.ptr[0],j.len[0]-2*G,j.image.pc,j.image.words,0,j.image.entry,true));''')
    return src.encode("ascii")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kernel", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    data = catalog()
    profile = data["profiles"]["iq2-external"]
    paths = {k: args.kernel / Path(v["path"]).name for k,v in profile["files"].items()}
    paths["source"] = SRC / "tensor/grouped_iq/project.xpu"
    paths["recipe"] = SRC / "tensor/grouped_iq/kernel.sh"
    files = read_files(profile, SRC, paths)
    review_bytes(profile, profile["route"], "dispatch", files, data["toolchain"]["tools"])
    loader = checked_source((SRC / "tensor/grouped_iq/single.c").read_bytes())
    args.out.mkdir()
    (args.out / "single.c").write_bytes(loader)
    (args.out / "iq2_image_policy.h").write_bytes(iq2_header(profile).encode("ascii"))


if __name__ == "__main__":
    main()
