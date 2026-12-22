declare -a movements_3=("I_reflexion" "II_extensor" "II_flexor" "III_Htls" "III_Shoulder_flexion" "III_pronation_supination" "IV_Shoulder_abduction" "IV_shoulder_flexion" "IV_pronation_supination" "B_wrist_dorsi_volar_0_" "B_wrist_dorsi_volar_90_" "B_wrist_circumduction" "D_" "D_horizontal" "D_waving")
declare -a movements_1=("H_elbow" "H_elbow" "H_shoulder" "H_P_shoulder" "H_wrist" "H_P_wrist")
declare -a times=("1" "2" "3")

for i in "${movements_3[@]}"
do
	for j in "${times[@]}"
	do
		bash run_demo_video.sh "${i}${j}"
	done
done


for i in "${movements_1[@]}"
do
	bash run_demo_video.sh "${i}"
done
