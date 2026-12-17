----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 11/18/2020 01:23:46 PM
-- Design Name: 
-- Module Name: Addr_ctrl - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: 
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- 
----------------------------------------------------------------------------------


library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use ieee.std_logic_arith.all;

-- Uncomment the following library declaration if using
-- arithmetic functions with Signed or Unsigned values
--use IEEE.NUMERIC_STD.ALL;

-- Uncomment the following library declaration if instantiating
-- any Xilinx leaf cells in this code.
--library UNISIM;
--use UNISIM.VComponents.all;

entity Addr_ctrl is
    Port ( clk  : in STD_LOGIC;
           addr : in std_logic_vector(3 downto 0);
           dout : out std_logic_vector(7 downto 0));
end Addr_ctrl;

architecture Behavioral of Addr_ctrl is
type rom_type is array (0 to 15) of std_logic_vector(7 downto 0);
constant rom : rom_type:=(
    x"1E", -- STATUS_REG
    x"22", -- OUTX_L_G
    x"23", -- OUTX_H_G
    x"24", -- OUTY_L_G
    x"25", -- OUTY_H_G
    x"26", -- OUTZ_L_G
    x"27", -- OUTZ_H_G
    x"28", -- OUTX_L_A
    x"29", -- OUTX_H_A
    x"2A", -- OUTY_L_A
    x"2B", -- OUTY_H_A
    x"2C", -- OUTZ_L_A
    x"2D", -- OUTZ_H_A
    x"0F", -- unused (WHO_AM_I) - Addr_Counter wraps after 12, never read
    x"0F", -- unused
    x"0F"  -- unused
);
BEGIN
    process(clk)
    begin
        if(rising_edge(clk))then
        dout<=rom(conv_integer(unsigned(addr)));
    end if;
end process;

end Behavioral;
