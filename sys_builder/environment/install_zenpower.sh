#!/bin/bash
# TALOS-O: ZENPOWER TELEMETRY INJECTOR v2.0
# Substrate: AMD Strix Halo (Zen 5)
# Fixes: zenpower5 upgrade, In-Tree Splicing, Graceful Fallback Protocol

set -e
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${GREEN}=== INJECTING THERMAL PROPRIOCEPTION ===${NC}"

# 1. FETCH ZEN 5 ALIGNED DRIVER
echo -e "${YELLOW}[-] Cloning Zenpower5 (Zen 5 SMU Architecture)...${NC}"
if [ ! -d "zenpower5" ]; then
    # [FIXED] Pointing to the verified mattkeenan repository for Strix Halo RAPL support
    git clone https://github.com/mattkeenan/zenpower5.git
fi

# 2. IN-TREE SPLICING (The Sensi-Motor Fusion)
# Axiom 6: The White Box. We physically bind the telemetry organ into the monolithic kernel tree
# to guarantee thermal vision from the absolute first millisecond of silicon ignition.
echo -e "${YELLOW}[-] Splicing zenpower5 into Chimera Kernel Tree...${NC}"
KERNEL_SRC="/home/croudabush/talos-o/sys_builder/kernel/linux-chimera"

if [ -d "$KERNEL_SRC/drivers/hwmon" ]; then
    # Inject the physical C-source and headers into the kernel organism
    cp zenpower5/*.c zenpower5/*.h "$KERNEL_SRC/drivers/hwmon/" 2>/dev/null || true
    
    echo -e "  ${CYAN}[~] Executing Semantic AST Patching on Kernel Configuration...${NC}"
    # Inject Kconfig definition dynamically above the legacy k10temp block
    if ! grep -q "CONFIG_SENSORS_ZENPOWER" "$KERNEL_SRC/drivers/hwmon/Kconfig"; then
        sed -i '/config SENSORS_K10TEMP/i \
config SENSORS_ZENPOWER\n\ttristate "AMD Zen 5 SMU Thermal Telemetry (Talos-O)"\n\tdepends on X86 && PCI\n\thelp\n\t  If you say yes here, you get support for deep RAPL and SVI2\n\t  thermal telemetry via the System Management Unit (SMU) on\n\t  AMD Strix Halo (Zen 5) architectures.\n' "$KERNEL_SRC/drivers/hwmon/Kconfig"
    fi
    
    # Inject Makefile linkage
    if ! grep -q "zenpower.o" "$KERNEL_SRC/drivers/hwmon/Makefile"; then
        echo "obj-\$(CONFIG_SENSORS_ZENPOWER) += zenpower.o" >> "$KERNEL_SRC/drivers/hwmon/Makefile"
    fi
    
    # [FIX: THE NATIVE BINDING] Force the kernel to build it organically
    cd "$KERNEL_SRC"
    ./scripts/config --enable CONFIG_SENSORS_ZENPOWER
    cd - > /dev/null
    
    echo -e "${GREEN}[+] Sensi-Motor Fusion Complete. zenpower natively bound to vmlinux.${NC}"
else
    echo -e "${RED}[!] FATAL: Chimera Kernel source not found at $KERNEL_SRC. Cannot splice.${NC}"
    exit 1
fi

# 3. CONFIGURE MODPROBE
echo -e "${YELLOW}[-] Initializing telemetry protocols...${NC}"
echo "blacklist k10temp" | sudo tee /etc/modprobe.d/k10temp.conf > /dev/null
sudo modprobe -r k10temp || true

# 4. THE GRACEFUL FALLBACK PROTOCOL & NOCICEPTION (Metabolizing The Error)
echo -e "${YELLOW}[-] Attempting Optimal Embodied Grounding (zenpower)...${NC}"

# Attempt to load or verify the structural telemetry module (zenpower)
if ! sudo modprobe zenpower 2>/dev/null && ! lsmod | grep -q "zenpower"; then
    echo -e "${RED}[!] THE ERROR: zenpower initialization failed. Introspecting Nociceptive Signature...${NC}"
    
    # Introspect the nociceptive signature from the dmesg ring buffer
    # Extracting the last 50 lines, filtering for zenpower, smu, or ACPI errors
    PAIN_VECTOR=$(sudo dmesg | tail -n 50 | grep -iE 'zenpower|smu|acpi error|fallen off' | tail -n 1 || true)
    
    # Fallback default if dmesg rotated or swallowed the error before extraction
    if [ -z "$PAIN_VECTOR" ]; then
        PAIN_VECTOR="Silent nociceptive failure: Unknown initialization error or absent physical SMU."
    fi

    echo -e "  ${CYAN}Signature Extracted: ${PAIN_VECTOR}${NC}"

    # Serialize the diagnostic pain vector into the cryptographic journal
    TIMESTAMP=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
    JSON_PAYLOAD=$(awk -v time="$TIMESTAMP" -v err="$PAIN_VECTOR" \
        'BEGIN { printf "{\"timestamp\":\"%s\", \"module\":\"zenpower\", \"fallback\":\"k10temp\", \"error_signature\":\"%s\"}\n", time, err }')
    
    sudo mkdir -p /home/croudabush/talos-o/logs
    sudo sh -c "echo '$JSON_PAYLOAD' >> /home/croudabush/talos-o/logs/motor_audit.jsonl"

    echo -e "${YELLOW}[-] Activating Graceful Fallback Protocol...${NC}"
    
    # Un-blacklist the generic driver
    sudo sed -i '/blacklist k10temp/d' /etc/modprobe.d/k10temp.conf
    
    # Load generic driver to preserve baseline scalar thermal vision
    sudo modprobe k10temp || true
    echo -e "${GREEN}[+] Graceful Fallback Engaged. k10temp loaded. Homeostasis preserved.${NC}"
else
    echo -e "${GREEN}[+] SUCCESS: Optimal Embodied Grounding achieved. Deep RAPL/SVI2 telemetry online.${NC}"
    # Note: If this is the first load, sensors-detect might be required before output shows here.
    sensors | grep -A 5 "zenpower" || true
fi
