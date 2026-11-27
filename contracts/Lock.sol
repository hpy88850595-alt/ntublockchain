// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title Lock - 时间锁示例合约
/// @notice 部署时存入 ETH，到达解锁时间后仅 owner 可提取
contract Lock {
    uint256 public immutable unlockTime;
    address payable public immutable owner;

    event Withdrawal(uint256 amount, uint256 when);

    error UnlockTimeNotInFuture();
    error TooEarly();
    error NotOwner();

    constructor(uint256 _unlockTime) payable {
        if (_unlockTime <= block.timestamp) revert UnlockTimeNotInFuture();
        unlockTime = _unlockTime;
        owner = payable(msg.sender);
    }

    function withdraw() external {
        if (block.timestamp < unlockTime) revert TooEarly();
        if (msg.sender != owner) revert NotOwner();

        uint256 amount = address(this).balance;
        emit Withdrawal(amount, block.timestamp);
        (bool ok, ) = owner.call{value: amount}("");
        require(ok, "transfer failed");
    }
}
