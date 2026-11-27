const { ethers } = require("hardhat");

async function main() {
  const unlockTime = Math.floor(Date.now() / 1000) + 60; // 60 秒后解锁
  const amount = ethers.parseEther("0.001");

  const lock = await ethers.deployContract("Lock", [unlockTime], { value: amount });
  await lock.waitForDeployment();

  console.log(`Lock deployed to ${lock.target}, unlockTime=${unlockTime}`);
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
