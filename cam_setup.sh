sudo modprobe v4l2loopback devices=1 card_label="LinuxStudioEffects Camera" exclusive_caps=1
echo 'KERNEL=="v4l2loopback", TAG+="uaccess"' | sudo tee /etc/udev/rules.d/99-v4l2loopback.rules
echo 'SUBSYSTEM=="video4linux", KERNEL=="video*", DRIVERS=="v4l2loopback", TAG+="uaccess"' | sudo tee -a /etc/udev/rules.d/99-v4l2loopback.rules
sudo udevadm control --reload-rules && sudo udevadm trigger /dev/v4l2loopback
