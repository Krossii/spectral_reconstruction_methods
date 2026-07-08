#!/bin/bash

cd /mnt/c/Users/chris/OneDrive/Desktop/spectral_reconstruction_methods
output="./dat/zero_T_reconstructions/hlt/econduct_B_x.dat"
> "$output"   # clear output file


for B in 0 2 4 6 8 10 12
do
    cd /mnt/c/Users/chris/OneDrive/Desktop/spectral_reconstruction_methods/hlt/reconstructions/emconduc_recs/
    file="./hlt_specf_n0.000_s0.400_l0.020.data_wilson_emconduc_24_36_b5.845_B${B}_x.txt"
    pwd

    value=$(awk 'NR==2 {print $2, $3}' "$file")
    cd /mnt/c/Users/chris/OneDrive/Desktop/spectral_reconstruction_methods
    printf "%s\t%s\n" "$B" "$value" >> "$output"
done
