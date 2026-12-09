#!/bin/sh

N00=9
N01=54
N02=99
N03=144
N04=189
N05=234
N06=280
N07=325
N08=370
N09=415
N10=460
N11=505

date=20251209
stat=abi
statu=ABI

/Users/ridley/Software/airglowrsss/Python/modules/FPIprocess_lasers_only.py ${statu}_L_*hdf5
mv ${stat}_lasers_${date}.txt ${stat}_lasers_${date}_first_pass.txt
/Users/ridley/Software/airglowrsss/Python/modules/FPIprocess_lasers_only.py ${statu}_L_*hdf5 -secondpass -login=${stat}_lasers_${date}_first_pass.txt


N0=${N00}
N1=${N11}

/opt/homebrew/bin/python3.15 /Users/ridley/Software/airglowrsss/Python/modules/FPIprocess_sky_only.py ${statu}_XR_*.hdf5 -laser=${stat}_lasers_${date}.txt -n0=${N0} -n1=${N1}
~/Software/PyITM/bin/logfile_plotter.py ${stat}_sky_${date}.txt -vars 6 7 -plotfile=los_temp.png



#/opt/homebrew/bin/python3.15 /Users/ridley/Software/airglowrsss/Python/modules/FPIprocess_sky_only.py KEV_XR_20251209_*.hdf5 -laser=kev_lasers_20251209.txt -n0=${N0} -n1=${N1}
#/home/ridley/Software/airglowrsss/Python/modules/FPIprocess_sky_only.py KEV_XR_20251209_*.hdf5 -laser=kev_lasers_20251209.txt -n0=${N0} -n1=${N1}
#mv kev_sky_20251209.txt kev_sky_20251209_n${N0}_n${N1}_v4.txt
