#!/bin/bash
exec /usr/sbin/hipcc -include /home/croudabush/talos-o/sys_builder/drivers/talos_polyfill.h "$@"
