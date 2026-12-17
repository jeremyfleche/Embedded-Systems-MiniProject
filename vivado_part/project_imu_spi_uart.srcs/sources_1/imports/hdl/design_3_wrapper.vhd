--Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
--Copyright 2022-2026 Advanced Micro Devices, Inc. All Rights Reserved.
----------------------------------------------------------------------------------
--Tool Version: Vivado v.2026.1 (win64) Build 6511674 Tue Jun 16 11:02:23 MDT 2026
--Date        : Thu Sep 24 18:51:20 2026
--Host        : DESKTOP-K3CU0LB running 64-bit major release  (build 9200)
--Command     : generate_target design_3_wrapper.bd
--Design      : design_3_wrapper
--Purpose     : IP block netlist
----------------------------------------------------------------------------------
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
library UNISIM;
use UNISIM.VCOMPONENTS.ALL;

entity design_3_wrapper is
  port (
    clk  : in  std_logic;
    en   : in  std_logic;
    rst  : in  std_logic;
    MISO : in  std_logic;

    CS   : out std_logic;
    SCLK : out std_logic;
    MOSI : out std_logic
    -- sout removed: tx_mod (debug UART) is no longer in design_3
  );
end design_3_wrapper;

architecture STRUCTURE of design_3_wrapper is
  component design_3 is
    port (
    clk  : in  std_logic;
    en   : in  std_logic;
    rst  : in  std_logic;
    MISO : in  std_logic;

    CS   : out std_logic;
    SCLK : out std_logic;
    MOSI : out std_logic
    -- sout removed: tx_mod (debug UART) is no longer in design_3
  );
  end component design_3;
begin
design_3_i: component design_3
  port map (
    clk => clk,
    en => en,
    rst => rst,
    MISO => MISO,
    CS => CS,
    SCLK => SCLK,
    MOSI => MOSI
  );
end STRUCTURE;
