const { time, loadFixture } = require("@nomicfoundation/hardhat-toolbox/network-helpers");
const { anyValue } = require("@nomicfoundation/hardhat-chai-matchers/withArgs");
const { expect } = require("chai");
const { ethers } = require("hardhat");

describe("Lock", function () {
  async function deployFixture() {
    const ONE_YEAR = 365 * 24 * 60 * 60;
    const lockedAmount = ethers.parseEther("1");
    const unlockTime = (await time.latest()) + ONE_YEAR;
    const [owner, other] = await ethers.getSigners();

    const lock = await ethers.deployContract("Lock", [unlockTime], { value: lockedAmount });
    return { lock, unlockTime, lockedAmount, owner, other };
  }

  it("sets unlockTime and owner", async function () {
    const { lock, unlockTime, owner } = await loadFixture(deployFixture);
    expect(await lock.unlockTime()).to.equal(unlockTime);
    expect(await lock.owner()).to.equal(owner.address);
  });

  it("holds the locked funds", async function () {
    const { lock, lockedAmount } = await loadFixture(deployFixture);
    expect(await ethers.provider.getBalance(lock.target)).to.equal(lockedAmount);
  });

  it("rejects an unlock time in the past", async function () {
    const latest = await time.latest();
    const Lock = await ethers.getContractFactory("Lock");
    await expect(Lock.deploy(latest, { value: 1 })).to.be.revertedWithCustomError(
      Lock,
      "UnlockTimeNotInFuture"
    );
  });

  it("reverts withdraw before unlock time", async function () {
    const { lock } = await loadFixture(deployFixture);
    await expect(lock.withdraw()).to.be.revertedWithCustomError(lock, "TooEarly");
  });

  it("reverts withdraw from non-owner", async function () {
    const { lock, unlockTime, other } = await loadFixture(deployFixture);
    await time.increaseTo(unlockTime);
    await expect(lock.connect(other).withdraw()).to.be.revertedWithCustomError(lock, "NotOwner");
  });

  it("lets owner withdraw after unlock time", async function () {
    const { lock, unlockTime, lockedAmount, owner } = await loadFixture(deployFixture);
    await time.increaseTo(unlockTime);
    await expect(lock.withdraw()).to.changeEtherBalances(
      [owner, lock],
      [lockedAmount, -lockedAmount]
    );
  });

  it("emits Withdrawal on withdraw", async function () {
    const { lock, unlockTime, lockedAmount } = await loadFixture(deployFixture);
    await time.increaseTo(unlockTime);
    await expect(lock.withdraw()).to.emit(lock, "Withdrawal").withArgs(lockedAmount, anyValue);
  });
});
