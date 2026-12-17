----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 11/15/2026 09:53:13 PM
-- Design Name: 
-- Module Name: IMU_new_data_gate - Behavioral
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

-- Uncomment the following library declaration if using
-- arithmetic functions with Signed or Unsigned values
--use IEEE.NUMERIC_STD.ALL;

-- Uncomment the following library declaration if instantiating
-- any Xilinx leaf cells in this code.
--library UNISIM;
--use UNISIM.VComponents.all;

entity IMU_new_data_gate is
  Port ( 
    clk : in STD_LOGIC;
    data_in : in STD_LOGIC_VECTOR (7 downto 0);
    data_ready : in STD_LOGIC;
    addres_count: in std_logic_vector(3 downto 0);
    
    data_out: out STD_LOGIC_VECTOR (7 downto 0);
    new_data : out STD_LOGIC;
    plus_count : out std_logic
  );
end IMU_new_data_gate;

architecture Behavioral of IMU_new_data_gate is

begin
    process(clk)
    begin
        if rising_edge(clk) then
            new_data   <= '0';
            plus_count <= '0';

            if data_ready = '1' then
                if addres_count = "0000" then
                    -- STATUS_REG byte: advance only if gyro AND accel have new data
                    if data_in(1 downto 0) = "11" then
                        plus_count <= '1';
                    end if;  -- else stay at 0 -> CTRL reads STATUS again
                else
                    -- data byte (address 1..12): forward it and advance
                    data_out   <= data_in;
                    new_data   <= '1';
                    plus_count <= '1';
                end if;
            end if;
        end if;
    end process;
end Behavioral;
