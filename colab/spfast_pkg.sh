#!/usr/bin/env bash
# On the VM: spfast_pkg.sh TAG...: gets the builds work/spfast/TAG.tar.zst and unpacks them to /content/spfast/TAG. Log /content/spfast/pkg.log, last line PKG_DONE or PKG_FAILED.
mkdir -p /content/spfast; cd /content/spfast; which zstd > /dev/null || { apt-get -qq update; apt-get -qq -o DPkg::Lock::Timeout=60 install -y zstd; } > /dev/null 2>&1
{ rc=0; for t in "$@"; do rm -f $t.tar.zst; bash /content/code/colab/fetch.sh work/spfast/$t.tar.zst /content/spfast && zstd -dcf $t.tar.zst | tar xf - && echo "got $t: $(ls $t | tr '\n' ' ')" || rc=1; done; [ $rc = 0 ] && echo PKG_DONE || echo PKG_FAILED; } > pkg.log 2>&1
